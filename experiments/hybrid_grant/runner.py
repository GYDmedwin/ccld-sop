"""Merge one_side telemetry and keep the relays draining during live handoff."""

import csv, json, os, socket, sqlite3, subprocess as sp, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from contextlib import ExitStack, closing
from cluster_manager.runtime.sop_cli import read_training, EventBus
from cluster_manager.runtime.balanced_health import BalancedInbox as Inbox
from adapters.runtime_events import NodeRelay
from adapters.probe_link import ProbeLink
from cluster_manager.runtime.sop import atomic_json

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


def rows(path):
    if not path.exists():
        return []
    return [
        json.loads(s)
        for s in path.read_bytes().splitlines(keepends=True)
        if s.endswith(b"\n")
    ]


def all_saved(root):
    """The rank-zero marker need not imply that the peer's stream has caught up."""
    digests = []
    for rank in range(16):
        saved = [
            row
            for row in rows(root / f"worker-{rank}.jsonl")
            if row["event"] == "saved"
        ]
        if not saved:
            return False
        (receipt,) = saved
        assert receipt["rank"] == rank and receipt["step"] == 89
        pair = receipt["model"], receipt["adamw"]
        assert all(re.fullmatch("[0-9a-f]{64}", x) for x in pair)
        digests.append(pair)
    assert digests[:8] == digests[8:]
    return True


def restart_snapshot(root):
    """Return a complete report only while the first common update is held.

    The relay can deliver the marker before all worker logs reach node zero.
    Do not infer absence from the order of different files.
    """

    request = os.environ["HYBRID_REQUEST"]
    assert re.fullmatch("[0-9a-f]{16}", request)
    meta = json.loads((root / "manifest.json").read_text())
    checkpoint = meta["resume_step"]
    assert meta["epoch"] == 1 and type(checkpoint) is int and checkpoint > 0
    first = checkpoint + 1
    events = sorted((root / "events").glob("*.jsonl"))
    if len(events) < 16:
        return None
    assert len(events) == 16
    group = {}
    for f in events:
        life = rows(f)
        if not life:
            return None
        (start,) = life
        r = start["rank"]
        assert r in range(16) and r not in group
        assert start["kind"] == "process_start" and start["instance"] == f.stem
        assert start["attempt"] == meta["attempt"] and start["epoch"] == 1
        logs = rows(root / f"worker-{r}.jsonl")
        steps = rows(root / "steps" / f.name)
        if len(logs) < 3 or not steps:
            return None
        layout, loaded, update = logs
        assert [x["event"] for x in logs] == ["layout", "loaded", "update"]
        assert all(x["rank"] == r and x["worker_pid"] == start["pid"] for x in logs)
        assert layout["device"] == int(start["device"]) == r % 8
        assert layout["groups"]["dp"] == [r % 8, r % 8 + 8]
        assert loaded["request"] == request and loaded["step"] == checkpoint
        for k in ("model", "adamw"):
            assert re.fullmatch("[0-9a-f]{64}", loaded[k])
        (receipt,) = steps
        assert receipt["kind"] == "step_end" and not receipt["skipped"]
        assert all(
            receipt[k] == start[k]
            for k in ("rank", "epoch", "instance", "attempt", "pid")
        )
        assert receipt["iteration"] == update["step"] == first
        assert receipt["consumed_samples"] == update["samples"] == 4 * first
        group[r] = dict(
            rank=r,
            pid=start["pid"],
            instance=f.stem,
            host=start["host"],
            device=layout["device"],
            model=loaded["model"],
            adamw=loaded["adamw"],
        )
    assert group[0]["host"] != group[8]["host"]
    for r in range(16):
        assert group[r]["host"] == group[8 * (r // 8)]["host"]
        assert all(group[r][k] == group[r ^ 8][k] for k in ("model", "adamw"))
    return dict(
        attempt=meta["attempt"],
        epoch=1,
        checkpoint=checkpoint,
        first=first,
        request=request,
        ranks=[group[i] for i in range(16)],
    )


def run(stack, trial):
    root = Path("result").resolve() / trial
    binding = ["--step-receipts", "--checkpoint", os.environ["CHECKPOINT"]]
    resume = os.environ["PHASE"] == "resume"
    stream = os.environ.get("HG_ARM") == "stream"
    assert trial == ("resume1" if resume else "auto1")
    assert os.environ["PHASE"] in ("auto", "resume")
    if resume:
        assert re.fullmatch("[0-9a-f]{16}", os.environ["HYBRID_REQUEST"])
        checkpoint = os.environ["HYBRID_CHECKPOINT"] if stream else "89"
        binding += ["--resume-step", checkpoint, "--epoch", "1"]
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
                os.environ.get(
                    "HYBRID_ATTEMPT",
                    os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"],
                ),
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
    if not rank and not resume and not stream:
        from adapters.reroute import listen
        from live import manager, Step

        m = manager(root, Step([]))
        planner = m.ctx.sop_planner
        inbox = planner.inbox
        route_wait = stack.enter_context(listen(planner))
    else:
        inbox = Inbox(root, "mixed")
    relay = NodeRelay(root, "mixed") if rank else None
    from boundary import BoundaryHealth

    inbox._transport_health = BoundaryHealth()
    bus = EventBus()
    peer = stack.enter_context(link(rank))
    probes = ProbeLink(inbox, peer, relay)
    history = stack.enter_context((root / "cm-history.jsonl").open("x", buffering=1))
    env.update(
        DEST=str(root), NCCL_CCLD_NODE_SOCKET=str(sock), LD_PRELOAD=env["CCLD_LIB"]
    )
    env.pop("EXTRA_US", None)
    env.pop("ARM", None)
    if resume or not rank:
        assert "TEST_RAIL" not in env and "TEST_BACKUP_GAP_US" not in env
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
    verify = None
    if not rank and resume:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))

    def tick():
        nonlocal cursor, pending, eof, previous, sealed, verify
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
        if relay:
            relay.probe.begin_batch()
        probes.poll()
        if rank:
            frames = []
            observations = []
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
                        # Sample heartbeats before step files but transmit them
                        # after the associated receipts, even across TCP reads.
                        target = observations if pat == "observations/*.jsonl" else frames
                        target.append(
                            json.dumps((str(f.relative_to(root)), msg)) + "\n"
                        )
            frames.extend(observations)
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
        # The manager follows the primary stream directly. Keep the relay and
        # collector live throughout, without a second writer of manager state.
        if sealed or (stream and not resume):
            return
        if resume:
            if not (root / "first").exists():
                return
            if verify is None:
                snapshot = restart_snapshot(root)
                if snapshot is None:
                    return
                assert not eof and all(p.poll() is None for p in procs)
                atomic_json(root / "restart-evidence.json", snapshot)
                from decision import verify_at_gate

                verify = pool.submit(verify_at_gate, root)
            if verify.done():
                if verify.result() is False:
                    raise RuntimeError("CM rejected restarted group")
                assert not eof and all(p.poll() is None for p in procs)
                assert not (root / "gate").exists()
                (root / "tmp.branch").write_text("continue")
                (root / "tmp.branch").replace(root / "gate")
                sealed = True
            return
        read_training(inbox, bus)
        inbox.next_poll = 0
        inbox.poll(bus)
        while (event := bus.get_event_nowait()) is not None:
            inbox.receive(event)
            planner.handle(event)
        if os.environ.get("SOP_GATE_TRIAL") and not planner.view.exits:
            planner.evaluate()
            planner.publish()
            status = planner.last_health or {}
        else:
            status = inbox.poll_transport()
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
        if (
            (root / "saved").exists()
            and status.get("common") == 89
            and status.get("performance") == "observed"
            and len(status.get("windows", [])) >= 3
            and all_saved(root)
        ):
            from decision import decide_at_gate

            assert all(p.poll() is None for p in procs)
            atomic_json(root / "observed.json", status)
            plan = decide_at_gate(root, status)
            sealed = True
            phase = os.environ["PHASE"]
            if phase == "auto":
                phase = "stop" if plan["action"] == "REPLACE" else "stay"
                assert plan["action"] in {"CONTINUE", "REPLACE"}
                Path(os.environ["SHARED"], "selected").write_text(phase)
            (root / "tmp.branch").write_text(phase)
            (root / "tmp.branch").replace(root / "gate")
            return

    deadline = time.monotonic() + 242
    while any(p.poll() is None for p in procs):
        if any(p.poll() not in (None, 0) for p in procs):
            for r, p in zip(ranks, procs):
                if p.poll() not in (None, 0):
                    print("failed", r, (root / f"rank-{r}.log").read_text()[-1740:])
            raise RuntimeError("worker failed")
        tick()
        if time.monotonic() > deadline:
            raise TimeoutError("training")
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
        assert sealed or (stream and not resume)
        print("done", trial, flush=True)
    assert not waiting
    print("receipts", rank, [p.wait() for p in procs], cr)
    assert not cr and all(p.returncode == 0 for p in procs)
    for r in ranks:
        log = (root / f"rank-{r}.log").read_text()
        assert "via NET/Socket" not in log and "via NET/NativeIB/" in log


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
