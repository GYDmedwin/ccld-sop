"""One local CM supervisor and one CCL-D collector per node. Node 0 merges evidence."""

import csv, json, os, socket, sqlite3, subprocess as sp, sys, time
from pathlib import Path
from contextlib import ExitStack, closing
from cluster_manager.runtime.sop_cli import read_training, EventBus
from cluster_manager.runtime.balanced_health import BalancedInbox as Inbox
from adapters.runtime_events import NodeRelay
from adapters.probe_link import ProbeLink

PY = sys.executable
cli = [PY, "-B", "-m", "cluster_manager.runtime.sop_cli"]
tools = Path(os.environ["CCLD_HOME"]) / "tools/ccld-deploy"
sys.path.insert(0, str(tools))
import re, select
from rolling import unpack
from ccld.tools.decode_ccld_binary import Event


def export(base):
    db = sqlite3.connect(
        (base / "rolling/node-0/recent.sqlite").as_uri() + "?mode=ro", uri=True
    )
    with (base / "native.csv").open("x") as out:
        w = csv.writer(out)
        w.writerow(
            "hash seq rank nranks kind op now start count global_rank world peer ordinal".split()
        )
        for (body,) in db.execute(
            "select raw from meta union all select body from parts"
        ):
            for blob in unpack(body):
                e = Event.from_buffer_copy(blob)
                if e.type in (3, 5, 7, 9, 10):
                    continue
                reg = e.type == 1 and e.algorithm == b"rank_v1"
                w.writerow(
                    [
                        format(e.hash, "016x"),
                        e.seq,
                        e.rank,
                        e.nranks,
                        e.type,
                        e.op.decode(),
                        e.nowNs,
                        e.startNs,
                        e.count,
                        int(e.protocol) if reg else "",
                        int(e.datatype) if reg else "",
                        e.frameBytes if e.mode & (1 << 29) else "",
                        (
                            e.frameChannels + (e.frameGroups << 32)
                            if e.mode & (1 << 29)
                            else ""
                        ),
                    ]
                )
    db.close()


def stop(p):
    if p.poll() is not None:
        return
    p.terminate()
    try:
        p.wait(4)
    except sp.TimeoutExpired:
        p.kill()
        p.wait()


def run(stack, trial):
    root = Path("result").resolve() / trial
    binding = ["--step-receipts", "--checkpoint", os.environ["CHECKPOINT"]]
    resume = os.environ["PHASE"] == "resume"
    if resume:
        binding += ["--resume-step", "89", "--epoch", "1"]
    env = json.loads(
        sp.check_output(
            [
                *cli,
                "init",
                root,
                "--job",
                "mixed",
                *binding,
                "--world",
                "16",
                "--tp",
                "4",
                "--pp",
                "2",
                "--order",
                "tp-cp-ep-pp-dp",
                "--attempt",
                os.environ["SLURM_JOB_ID"]
                + "."
                + os.environ["SLURM_STEP_ID"]
                + "."
                + os.environ["MASTER_PORT"],
            ]
        )
    )
    watcher = root / "watch"
    watcher.mkdir(mode=0o700)
    (watcher / "job.json").write_text(json.dumps(dict(mode="offline", nodes=1)))
    (watcher / "auto.json").write_text(
        json.dumps(
            dict(
                watch=False,
                rolling=dict(ops=65536, seconds=0, mib=192),
            )
        )
    )
    sock = root / "stream.sock"
    env = dict(
        os.environ,
        **env,
        CCLD_SOP_Q2="plan",
        CCLD_RUN=str(watcher),
        CCLD_OFFLINE_KEEP_OPS="65536",
        CCLD_OFFLINE_MAX_MIB="192",
        CCLD_OFFLINE_KEEP_SECONDS="0",
        CCLD_WATCH_WORKERS="1",
    )

    def launch(name, ready, *params):
        out = stack.enter_context((watcher / f"{name}.log").open("x"))
        p = sp.Popen(
            [PY, "-B", "-u", tools / (name + ".py"), *params],
            env=env,
            stdout=out,
            stderr=sp.STDOUT,
        )
        stack.callback(stop, p)
        deadline = time.monotonic() + 18
        while not ready.exists():
            if p.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(name + " startup failed")
            time.sleep(0.04)
        return p

    collector = launch("rolling", sock, "serve", "0", sock)
    rank = int(env["NODE_RANK"])
    route_wait = time.sleep
    planner = None
    if not rank and not resume:
        from adapters.reroute import listen
        from live import manager, Step

        m = manager(root, Step([]))
        planner = m.ctx.sop_planner
        if os.environ.get("SOP_GATE_TRIAL", "").startswith("hold"):
            # Fault fixture: replay an outstanding, unresolved job handoff.
            (root / "hold.json").write_text(json.dumps(dict(
                **planner.inbox.binding, job=planner.inbox.job, action="HOLD",
                reason="handoff_unknown",
            )))
        inbox = planner.inbox
        route_wait = stack.enter_context(listen(planner))
    else:
        inbox = Inbox(root, "mixed")
    relay = NodeRelay(root, "mixed") if rank else None
    from boundary import BoundaryHealth

    if os.getenv("SOP_INFLIGHT") == "1" and os.getenv("SOP_GATE_TRIAL"):
        from adapters.flight import FlightHealth

        legacy = os.getenv("CCLD_SOP_LEGACY_REROUTE") == "1"
        inbox._transport_health = (
            FlightHealth.from_command(planner)
            if planner and not legacy and (root / "reroute.jsonl").exists()
            else FlightHealth(legacy=legacy)
        )
    else:
        inbox._transport_health = (
            BoundaryHealth.from_command(planner)
            if planner and (root / "reroute.jsonl").exists()
            else BoundaryHealth()
        )
    trace = None
    priority = False
    if planner and os.getenv("SOP_INFLIGHT") == "1":
        # Both receiver timing arms keep the same Job policy.
        mode = "eager" if trial.startswith(("probe", "fan")) else trial.rstrip("0123456789")
        priority = mode in ("job", "eager")
        if mode in ("urgent", "serial", "eager"):
            from dispatch import DispatchTrace

            trace = DispatchTrace(stack, planner, mode)
        if not trial.startswith(("serial", "legacy")):
            stack.enter_context(inbox.runtime_events.background_probe())
    bus = EventBus()
    peer = stack.enter_context(link(rank))
    probes = ProbeLink(inbox, peer, relay)
    history = stack.enter_context((root / "cm-history.jsonl").open("x", buffering=1))
    env.update(
        DEST=str(root), NCCL_CCLD_NODE_SOCKET=str(sock), LD_PRELOAD=env["CCLD_LIB"]
    )
    env.pop("EXTRA_US", None)
    env.pop("ARM", None)
    if trial.startswith("host"):
        # Use the platform's supplied SHCA v8 implementation under the same CCL-D RCCL.
        lib = Path(os.environ["SOP_RDMA_PLUGIN"])
        assert lib.is_file()
        env["NCCL_NET_PLUGIN"] = str(lib)
        env.pop("NCCL_NET", None)
        env["NCCL_NET_GDR_LEVEL"] = "LOC"
        (root / "site.sha256").write_text(
            sp.check_output(["sha256sum", lib], text=True)
        )
    if trial.startswith(("single", "balance")):
        env["ARM"] = "1"
    procs = []
    ranks = range(rank * 8, rank * 8 + 8)
    for r in ranks:
        out = stack.enter_context((root / f"rank-{r}.log").open("x"))
        child = dict(env, RANK=str(r), LOCAL_RANK=str(r % 8), NCCL_IB_HCA=f"shca_{r%4}")
        worker = sp.Popen(
            [*cli, "supervise", root, "--", PY, "-B", "-u", "train.py"],
            env=child,
            stdout=out,
            stderr=sp.STDOUT,
        )
        stack.callback(stop, worker)
        procs.append(worker)
    cursor = 0
    db = stack.enter_context(
        closing(
            sqlite3.connect(
                (watcher / "rolling/node-0/recent.sqlite").as_uri() + "?mode=ro",
                uri=True,
                timeout=0.15,
            )
        )
    )
    collective = {
        r: stack.enter_context((root / f"collective-{r}.jsonl").open("x", buffering=1))
        for r in ranks
    }
    mapping = {}
    waiting = []
    pending = b""
    eof = False
    previous = None
    sealed = False

    def tick(*, check=False):
        nonlocal cursor, pending, eof, previous, sealed
        if trace:
            start = section = trace.start()
        try:
            rows = db.execute(
                "select rowid,body from parts where rowid>? order by rowid", (cursor,)
            ).fetchall()
        except sqlite3.OperationalError:
            rows = []
        if rows and len(mapping) < 48:
            for (body,) in db.execute("select raw from meta"):
                for blob in unpack(body):
                    e = Event.from_buffer_copy(blob)
                    if e.type == 1 and e.algorithm == b"rank_v1":
                        mapping[e.hash, e.rank] = int(e.protocol)
        for rowid, body in rows:
            for blob in unpack(body):
                e = Event.from_buffer_copy(blob)
                if (
                    e.type == 4
                    and e.op == b"AllReduce"
                    and e.nranks == 2
                    and e.count >= 1_000_000
                ):
                    waiting.append(e)
            cursor = rowid
        keep = []
        for e in waiting:
            r = mapping.get((e.hash, e.rank))
            if r is None:
                keep.append(e)
                continue
            assert r in ranks
            print(
                json.dumps(
                    dict(
                        rank=r,
                        local_rank=e.rank,
                        comm=format(e.hash, "016x"),
                        seq=e.seq,
                        start=e.startNs,
                        end=e.nowNs,
                        count=e.count,
                        ms=(e.nowNs - e.startNs) / 1e6,
                    )
                ),
                file=collective[r],
            )
        waiting[:] = keep
        if trace:
            section = trace.finish("collect", section)
        if relay:
            relay.probe.begin_batch()
        probes.poll()
        if rank:
            frames = []
            for pat in (
                "events/*.jsonl",
                "observations/*.jsonl",
                "steps/*.jsonl",
                "worker-*.jsonl",
                "transport-*.jsonl",
                "collective-*.jsonl",
                "rdma-*.jsonl",
                "hardware/*.jsonl",
            ):
                for f in root.glob(pat):
                    for raw in inbox.lines(f):
                        msg = json.loads(raw)
                        if msg.get("event") in ("inject", "partial_write"):
                            continue
                        if pat in ("events/*.jsonl", "transport-*.jsonl", "rdma-*.jsonl"):
                            relay.observe(msg)
                        frames.append(
                            json.dumps((str(f.relative_to(root)), msg)) + "\n"
                        )
            if frames:
                peer.sendall("".join(frames).encode())
            return
        while not eof and select.select([peer], [], [], 0)[0]:
            block = peer.recv(65536)
            if not block:
                eof = True
                break
            pending += block
            while b"\n" in pending:
                row, pending = pending.split(b"\n", 1)
                name, msg = json.loads(row)
                if not re.fullmatch(
                    r"(?:(?:events|steps|observations|hardware)/[0-9a-f]{32}|(?:transport|worker|collective|rdma)-(?:8|9|1[0-5]))\.jsonl",
                    name,
                ) or msg["rank"] not in range(8, 16):
                    raise RuntimeError("invalid evidence stream")
                (root / name).parent.mkdir(exist_ok=True)
                with (root / name).open("a") as f:
                    print(json.dumps(msg), file=f)
        if resume or sealed:
            return
        if trace:
            section = trace.finish("relay", section)
        read_training(inbox, bus)
        inbox.next_poll = 0
        inbox.poll(bus)
        while (event := bus.get_event_nowait()) is not None:
            inbox.receive(event)
            planner.handle(event)
        if trace:
            section = trace.finish("events", section)
        if check:
            # Drain the whole event batch (including exits) before deciding.
            # One cooperative check, then always finish evaluation and publication.
            route_wait(0, trace=trace, at="events")
            if trace:
                section = trace.finish("priority", section)
        if os.environ.get("SOP_GATE_TRIAL") and not planner.view.exits:
            planner.evaluate()
            if trace:
                section = trace.finish("evaluate", section)
            planner.publish()
            status = planner.last_health or {}
        else:
            status = inbox.poll_transport()
        if (
            (root / "saved").exists()
            and status.get("common") == 89
            and status.get("performance") == "observed"
            and len(status.get("windows", [])) >= 3
        ):
            from decision import decide_at_gate

            assert all(p.poll() is None for p in procs)
            plan = decide_at_gate(root, status)
            sealed = True
            phase = os.environ["PHASE"]
            if phase == "auto":
                phase = "stop" if plan["action"] == "REPLACE" else "stay"
                assert plan["action"] in {"CONTINUE", "REPLACE"}
                Path(os.environ["SHARED"], "selected").write_text(phase)
            from cluster_manager.runtime.sop import atomic_json

            (root / "tmp.branch").write_text(phase)
            (root / "tmp.branch").replace(root / "gate")
            return
        if previous != status:
            previous = status
            inbox.save()
            print(
                json.dumps(
                    dict(
                        wall_ns=time.time_ns(),
                        worker_live=all(p.poll() is None for p in procs),
                        **status,
                    )
                ),
                file=history,
            )

        if trace:
            trace.finish("publish", section)
            trace.tick(start)

    deadline = time.monotonic() + 242
    while any(p.poll() is None for p in procs):
        if any(p.poll() not in (None, 0) for p in procs):
            for r, p in zip(ranks, procs):
                if p.poll() not in (None, 0):
                    print("failed", r, (root / f"rank-{r}.log").read_text()[-1740:])
            raise RuntimeError("worker failed")
        controlled = trace and trace.observe_first
        tick(check=priority and not controlled)
        if time.monotonic() > deadline:
            raise TimeoutError("training")
        if controlled:
            # One real observation on socket readiness in both timing arms.
            if route_wait(0.055, trace=trace, defer=True):
                tick(check=priority)
                route_wait(0, trace=trace)
        elif trace:
            route_wait(0.055, trace=trace)
        else:
            route_wait(0.055)
    time.sleep(0.2)
    collector.terminate()
    cr = collector.wait(12)
    tick()
    export(watcher)
    if rank:
        peer.shutdown(socket.SHUT_WR)
    else:
        deadline = time.monotonic() + 12
        while not eof:
            tick()
            if time.monotonic() > deadline:
                raise TimeoutError("relay")
            time.sleep(0.04)
        assert not pending
        tick()
        assert resume or sealed or os.environ.get("SOP_GATE_TRIAL")
        print("done", trial, flush=True)
    assert not waiting
    print("receipts", rank, [p.wait() for p in procs], cr)
    assert not cr and all(p.returncode == 0 for p in procs)
    for r in ranks:
        log = (root / f"rank-{r}.log").read_text()
        assert (
            "via NET/Socket" not in log
            and (
                "via NET/IBext_v8/" if trial.startswith("host") else "via NET/NativeIB/"
            )
            in log
        )


def link(rank):
    addr = (os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]) + 1)
    if rank:
        for _ in range(240):
            try:
                s = socket.create_connection(addr, timeout=2)
                s.settimeout(6)
                return s
            except ConnectionRefusedError:
                time.sleep(0.08)
        raise TimeoutError("CM not ready")
    with socket.socket() as server:
        server.bind(addr)
        server.listen(1)
        server.settimeout(50)
        conn, remote = server.accept()
        if remote[0] != os.environ["RDMA_PEER_IP"]:
            conn.close()
            raise RuntimeError("unexpected telemetry source")
        return conn


if __name__ == "__main__":
    with ExitStack() as stack:
        run(stack, sys.argv[1])
