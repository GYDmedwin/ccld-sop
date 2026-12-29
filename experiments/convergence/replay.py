"""Replay recorded jobs with controlled spacing of two independent failures."""

from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
import socket
import struct
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

from tools.replay_benefit import ARCHIVE, ingest, r, start
from adapters.flight import FlightHealth
from adapters.reroute import ask, listen
from adapters.route_worker import validate
from adapters.sharing import Sharing
from ccld_sop.capacity import Quote
from ccld_sop.reroute import request_id
from experiments.one_side.boundary import BoundaryHealth


def recorded_quotes():
    base = r.OUTPUT / "CCLD-JobCluster/late-grant-live/runs"
    for name in ("late1", "history2"):
        with tarfile.open(base / (name + ".out.tgz")) as f:

            def read(path):
                return [
                    json.loads(x)
                    for x in f.extractfile("./result/node-0/" + path + ".jsonl")
                ]

            events = read("resumed/capacity")
            cfg = read("chain")[0]["config"]
        (returned,) = [x for x in events if x["event"] == "abandon"]
        pause = returned["benefit"]["pause_s"]
        windows = []
        for row in events:
            if row["event"] != "ask" or row["mono"] <= returned["mono"]:
                continue
            left = (cfg["end"] - row["common"]) * cfg["sequence"] * cfg["batch"]
            windows.append(
                dict(
                    step=row["common"],
                    rates=row["rates"],
                    stay_s=left / row["rates"]["current"],
                )
            )
        yield dict(name=name, pause=pause, windows=windows)


class Recorder:
    def quote(self, req):
        return Quote(req, None, None)


def quote_calls(root, item, hosts, port=None):
    """No old verdict or later measurement is supplied to the live ASK path."""
    job, attempt, epoch = port.scope if port else ("1", "quote", 0)
    inbox = NS(binding=dict(attempt=attempt, epoch=epoch))
    p = NS(inbox=inbox, root=root, manager=NS(job_name=job))
    session = Sharing(
        p, port or Recorder(), job, profile=dict(pause_s=item["pause"]), budget_ms=30000
    )
    sent, skipped = [], []
    try:
        for obs in item["windows"]:
            p.updated = obs["step"]
            report = dict(window=[p.updated], stay_s=obs["stay_s"], rates=obs["rates"])
            facts = NS(common_update=p.updated, hosts=hosts)
            session.ask(facts, report)
            if session.pending is None:
                skipped.append(p.updated)
                continue
            sent.append(p.updated)
            session.pending[1].result(timeout=8)
            assert session.ask(facts, report)["quote_id"]
    finally:
        session.close()
    return dict(before=len(item["windows"]), after=len(sent), skipped=skipped)


def wire(p, report, gate, pool):
    # Use the real emergency socket and binary permit layout in the in-flight arm.
    if report.get("kind") != "inflight":
        future = pool.submit(ask, p.root, report)
        gate(2)
        return bool(validate(future.result(timeout=3), report))
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(3)
        client.connect(str(p.root / "route.sock"))
        client.sendall(json.dumps(report).encode() + b"\n")
        gate(2)
        reply = client.makefile("rb").read()
        if not reply:
            return False
        assert struct.unpack("<QQii32s", reply) == (
            report["cid"],
            report["seq"],
            report["tag"],
            report["dst"],
            request_id(report).encode(),
        )
        return True


def source_for(mode):
    return (
        ARCHIVE / "evidence/first/result/node-0/balance0"
        if mode == "flight"
        else r.OUTPUT / "CCLD-StreamHybrid/runs/confirm/result/node-0/auto1"
    )


def exercise(root, mode, source=None, port=None):
    """Separate simultaneous archived streams into steps 41 and 44, never edit the source."""
    flight = mode == "flight"
    observer = FlightHealth if flight else BoundaryHealth
    source = source or source_for(mode)
    job = start(source, root)
    p = job.ctx.sop_planner
    p.inbox._transport_health = observer()
    if port:
        p.reports.connect(port)
    staged = root / "staged"
    staged.mkdir()
    (staged / "steps").mkdir()
    ingest(NS(ctx=NS(sop_inbox=NS(root=staged))), source, -1, 45)

    def advance(low, high):
        ingest(job, staged, low, high)

    flows = {}
    for file in staged.glob("transport-*.jsonl"):
        rows = r.lines(file)
        file.unlink()
        for row in rows:
            if (
                row["event"] in ("both_rts", "primary_rts", "progress")
                and row["seq"] <= 1280
            ):
                r.append(root / file.name, row)
            elif (
                row["event"]
                in ("boundary_switch", "acked", "replay", "delivered", "rx_cq_error")
                and row["seq"] <= 1281
            ):
                flows.setdefault(row["rank"], []).append(row)
    advance(-1, 40)
    r.tick(job)
    keys = []
    with listen(p) as gate, ThreadPoolExecutor(max_workers=1) as pool:
        for index, (src, dst, at) in enumerate(((8, 0, 40), (12, 4, 43))):
            if index:
                advance(42, 43)
                r.tick(job)
            if flight:
                (err,) = [x for x in flows[dst] if x["event"] == "rx_cq_error"]
                report = dict(
                    job=p.inbox.job,
                    **p.inbox.binding,
                    kind="inflight",
                    src=src,
                    dst=dst,
                    instance=p.view.instances[dst]["instance"],
                    pid=err["pid"],
                    status=5,
                    cid=err["id"],
                    seq=at * 32 + 1,
                    completed=at * 32,
                    posted=at * 32 + 4,
                    tag=err["tag"],
                    ready=True,
                )
            else:
                report = dict(
                    job=p.inbox.job,
                    **p.inbox.binding,
                    after=at,
                    ranks=[
                        [
                            p.view.instances[i]["instance"],
                            at,
                            i ^ 8,
                            2 if i == src else 0,
                            True,
                        ]
                        for i in range(16)
                    ],
                )
            assert wire(p, report, gate, pool)
            assert not wire(p, report, gate, pool)
            key = request_id(report)
            keys.append(key)
            advance(at, at + 2)
            held = []
            for rank in (src, dst):
                step = next(
                    row
                    for row in r.lines(staged / f"worker-{rank}.jsonl")
                    if row["event"] == "update" and row["step"] == at + 1
                )
                for initial in flows[rank]:
                    if flight and (
                        initial["id"] != report["cid"]
                        or initial["event"] == "boundary_switch"
                    ):
                        continue
                    row = initial.copy()
                    if flight:
                        row["request"] = key
                    if index:
                        for field in ("seq", "completed", "posted"):
                            row[field] += 32 * (at - 40)
                        # Bind the retimed endpoint to its own rank's local interval.
                        row["mono"] = step["begin"] + (
                            2000 if row["event"] in ("acked", "delivered") else 1000
                        )
                    path = root / f"transport-{rank}.jsonl"
                    if row["event"] == "delivered":
                        held.append((path, row))
                    else:
                        r.append(path, row)
            r.tick(job)
            assert held and p.last_health["transport"] == "unconfirmed"
            assert p.reports.revision == index
            for path, row in held:
                r.append(path, row)
            r.tick(job)
            assert p.last_health["reroute_request"] == key, p.last_health
            assert (
                p.reports.last.operation == key[:16]
                and p.reports.last.result == "resumed"
            )
            assert not wire(p, report, gate, pool)
    restored = observer.from_command(p)
    for kind in ("worker", "collective", "transport"):
        for file in root.glob(f"{kind}-*.jsonl"):
            for row in r.lines(file):
                restored.add(kind, row)
    assert restored.assess(p.view)["reroute_request"] == keys[-1]
    if port:
        p.reports.close()
        assert not p.reports.pending
    commands = r.lines(root / "reroute.jsonl")
    impacts = r.lines(root / "job-impact.jsonl")
    assert [x["request"] for x in commands] == keys
    assert [x["operation"] for x in impacts] == [key[:16] for key in keys]
    assert [(x["basis"], x["common"]) for x in impacts] == [(41, 42), (44, 45)]
    return dict(
        epoch=p.inbox.binding["epoch"],
        grants=keys,
        duplicate_refusals=4,
        missing_receipts_held=2,
        restored=True,
        impacts=impacts,
    )


def main():
    logging.disable(logging.INFO)
    result = {}
    for mode in ("flight", "boundary"):
        with TemporaryDirectory(dir="/tmp") as temp:
            result[mode] = exercise(Path(temp), mode)
    for item in recorded_quotes():
        with TemporaryDirectory() as temp:
            result[item["name"]] = quote_calls(Path(temp), item, ["a", "b"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
