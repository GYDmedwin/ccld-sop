"""One local request from the control-group leader to the job supervisor."""

from contextlib import contextmanager
import fcntl
import json
import os
import select
import socket
import struct
import time

from ccld_sop.reroute import request_id


def _read(connection):
    with connection.makefile("rb") as stream:
        raw = stream.readline(65537)
    return _decode(raw)


def _decode(raw):
    if not raw.endswith(b"\n") or len(raw) > 65536:
        raise ValueError("incomplete communication control message")
    msg = json.loads(raw)
    if not isinstance(msg, dict):
        raise ValueError("invalid communication control message")
    return msg


def _send(connection, msg):
    connection.sendall(json.dumps(msg, separators=(",", ":")).encode() + b"\n")


def ask(root, report):
    """A missing, malformed or late reply never authorizes a route change."""
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(3)
            client.connect(str(root / "route.sock"))
            _send(client, report)
            return _read(client)
    except (ValueError, OSError):
        return {}


@contextmanager
def listen(planner):
    """Run in the planner's own event loop, never on a concurrent decision thread."""
    path = planner.root / "route.sock"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(path))
        os.chmod(path, 0o600)
        server.listen(1)

        server.setblocking(False)
        conn = start = None
        partial = bytearray()
        expires = accepted = 0

        def wait(seconds, *, trace=None, defer=False, at="idle"):
            """One request at most. Keep fragmented input across observation passes."""
            nonlocal conn, start, expires, accepted
            if conn is None:
                if not select.select([server], [], [], seconds)[0]:
                    return False
                if trace and start is None:
                    start = trace.start()
                if defer:
                    # Timing fixture only. Leave the connection in the backlog.
                    return True
                try:
                    conn, _ = server.accept()
                except BlockingIOError:
                    return False
                accepted = time.monotonic_ns()
                expires = accepted + 2_000_000_000
            try:
                remaining = (expires - time.monotonic_ns()) / 1e9
                if remaining <= 0:
                    raise ValueError("expired communication control message")
                conn.settimeout(min(seconds, remaining))
                block = conn.recv(65537 - len(partial))
                if not block:
                    raise ValueError("closed communication control message")
                partial.extend(block)
                if b"\n" not in partial and len(partial) <= 65536:
                    return False
                report = _decode(bytes(partial))
            except (BlockingIOError, socket.timeout):
                return False
            except (ValueError, OSError):
                conn.close()
                conn = start = None
                partial.clear()
                return False

            client, clock = conn, start
            conn = start = None
            partial.clear()
            with client as conn_out:
                try:
                    if trace:
                        read = time.monotonic_ns()
                    if at == "events":
                        # Catch newer completion cursors before granting. Ordinary
                        # aggregation will resume at the same per-file offsets.
                        if report.get("kind") != "inflight":
                            return False
                        inbox = planner.inbox
                        inbox._transport_health.ingest(inbox, ("transport",))
                    reply = planner.reroute(report)
                    if report.get("kind") == "inflight":
                        # The native receiver forwards these same bytes to its peer.
                        if reply["action"] == "REPLAY":
                            conn_out.sendall(
                                struct.pack(
                                    "<QQii32s",
                                    report["cid"],
                                    report["seq"],
                                    report["tag"],
                                    report["dst"],
                                    reply["request"].encode(),
                                )
                            )
                        if trace:
                            trace.finish(
                                "listen", clock, ready=clock[0], accept=accepted, read=read,
                                observe_first=trace.observe_first, mode=trace.mode,
                                served_early=at == "events", at=at,
                            )
                        return  # EOF without a complete grant means no replay.
                    _send(conn_out, reply)
                except (ValueError, OSError):
                    # Lost delivery does not trigger a second command.
                    return

        try:
            yield wait
        finally:
            if conn is not None:
                conn.close()
            path.unlink(missing_ok=True)


def commands(stream, inbox):
    """Only grants on this exact execution can be replayed into an observer."""
    rows = []
    for line in stream:
        row = _decode(line.encode())
        report = row["report"]
        if (report["job"] != inbox.job or row["request"] != request_id(report)
                or any(report[k] != v for k, v in inbox.binding.items())
                or row["action"] not in ("WAIT", "REROUTE", "REPLAY")):
            raise ValueError("unbound communication command")
        rows.append(row)
    if not rows:
        raise ValueError("missing communication command")
    return rows


def _independent(planner, rows, reply, report):
    if any(row["request"] == reply["request"] for row in rows):
        return False
    grants = [r for r in rows if r["action"] != "WAIT"]
    if not grants:
        return True
    # A new command must follow both verified delivery and common progress.
    # The log alone cannot prove that the old executor actually ran.
    last = grants[-1]["request"]
    progress = planner.reports.last
    observer = planner.inbox._transport_health
    # A new receive error can arrive before its own command. It does not
    # invalidate an independently completed operation on another connection.
    if (not progress or progress.operation != last[:16] or progress.result != "resumed"
            or getattr(observer, "confirmed", None) != last or observer.invalid):
        return False
    # The private transport can switch each connection only once.
    if report.get("kind") == "inflight":
        return all(r["action"] == "REPLAY" and r["report"]["cid"] != report["cid"]
                   for r in grants)
    targets = {tuple(sorted(pair)) for pair in reply.get("pairs", ())}
    return all(r["action"] == "REROUTE" and r["report"]["after"] < report["after"]
               and not any(tuple(sorted(pair)) in targets for pair in r["pairs"])
               for r in grants)


def evaluate(planner, report):
    """One outstanding intervention per execution, one switch per connection."""
    from ccld_sop.reroute import decide_reroute, decide_replay

    start = time.monotonic_ns()
    session = planner.capacity
    busy = (
        planner.blocked
        or planner.down
        or planner.inbox.closed
        or planner.inbox.skipped
        or planner.pending
        or (planner.root / "hold.json").exists()
        or (session and (session.activated or session.hold or session.operation))
        or (planner.previous or {}).get("action") in ("RESTART_SAME", "REPLACE", "SHRINK")
    )
    state = dict(
        job=planner.manager.job_name,
        binding=planner.inbox.binding,
        view=planner.view,
        busy=busy,
    )
    if report.get("kind") == "inflight":
        reply = decide_replay(report, health=planner.inbox._transport_health, **state)
    else:
        reply = decide_reroute(report, **state)
    reply.update(request=request_id(report), decision_ns=time.monotonic_ns() - start)
    # Foreign/stale evidence and missing witnesses cannot claim this boundary.
    if reply["reason"] not in (
        "drained_pair_available",
        "replay_available",
        "job_action_pending",
        "missing_safe_path",
    ):
        return reply
    # Serialize check and append, including after a Job restart. A damaged
    # journal, a competing writer or an unconfirmed action grants nothing.
    path = planner.root / "reroute.jsonl"
    refused = dict(action="WAIT", pairs=[], reason="already_handled", request=reply["request"])
    try:
        try:
            stream, fresh = path.open("x+"), True
        except FileExistsError:
            stream, fresh = path.open("r+"), False
        with stream as out:
            fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not fresh and not _independent(
                planner, commands(out, planner.inbox), reply, report
            ):
                return refused
            out.seek(0, os.SEEK_END)
            print(json.dumps(dict(
                **reply, report=report, planner_pid=os.getpid(),
                progress=(planner.view.steps.updated if planner.view.steps else None),
                received_ns=start, decided_ns=time.monotonic_ns(),
            )), file=out, flush=True)
    except (KeyError, OSError, TypeError, ValueError):
        return refused
    if reply["action"] == "REPLAY":
        planner.inbox._transport_health.expect_replay(
            report["cid"], report["seq"], report["src"], report["dst"], reply["request"]
        )
    if reply["action"] == "REROUTE":
        health = planner.inbox._transport_health
        if hasattr(health, "expect_reroute"):
            health.expect_reroute(reply["pairs"], report["after"], reply["request"])
    return reply
