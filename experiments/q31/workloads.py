"""Inputs only: training, a stream break, one supervised exit, virtual health events."""

from contextlib import ExitStack
from pathlib import Path
import subprocess as sp
import os, sys, json, time, secrets
import expand as e
import inventory as inv
from cluster_manager.runtime.sop import atomic_json as emit

e.isolate()
e.gpu = True
cfg = json.loads((Path(os.environ["OUT"]) / "provision.json").read_text())
tiles = int(Path("/result/tiles").read_text())
log = Path("events.jsonl").open("x", buffering=1)
jobs = {}
children = {}
a, c = Path.cwd() / "a", Path.cwd() / "c"


def stamp(event, **kw):
    print(json.dumps(dict(event=event, mono=time.monotonic_ns(), **kw)), file=log)
    print(event, kw, flush=True)


def read(p):
    return json.loads(p.read_text())


def until(test, limit=60):
    end = time.monotonic() + limit
    while True:
        for name, p in children.items():
            if p.poll() not in (0, None):
                raise RuntimeError(f"{name} exited {p.returncode}")
        if test():
            return
        if time.monotonic() > end:
            raise TimeoutError(str(test))
        time.sleep(0.02)


def snapshot(phase):
    records = [
        e.fields(r) for r in e.run("scontrol", "-o", "-d", "show", "nodes").splitlines()
    ]
    stamp(
        "snapshot",
        phase=phase,
        jobs={k: e.inspect(j) for k, j in jobs.items()},
        nodes={
            n["NodeName"]: [n["State"], n["GresUsed"].split("(")[0], n.get("Comment")]
            for n in records
        },
    )


def start(root, title, program, *args):
    f = stack.enter_context((root / (title + ".log")).open("x"))
    cmd = [sys.executable, "-B", "-u", program, *args]
    p = sp.Popen(
        cmd,
        stdout=f,
        stderr=sp.STDOUT,
        env=dict(
            os.environ,
            DEST=str(root),
            CCLD_SOP_Q2="plan",
            MICRO_BATCH="2",
            INTERVAL_MONITOR="1",
        ),
    )
    children[root.name + title] = p

    def stop():
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(3)
            except sp.TimeoutExpired:
                p.kill()
                p.wait()

    stack.callback(stop)


def alert(c=c):
    path = c / "watch/watch.jsonl"
    if not (c / "armed").exists() or not path.exists():
        return False
    return any(
        json.loads(x).get("kind") == "H1"
        and json.loads(x).get("op_count") == read(c / "state.json")["op"]
        for x in path.read_text().splitlines(True)
        if x.endswith("\n")
    )


def inject(c=c):
    state = read(c / "state.json")
    pid = state["pids"]["1"]
    assert (
        pid > 1
        and int(Path(f"/proc/{pid}/stat").read_text().split()[3])
        == children[c.name + "agent"].pid
    )
    assert b"/ft/runtime/worker.py" in Path(f"/proc/{pid}/cmdline").read_bytes()
    node = state["hosts"][1]
    stamp("inject", node=node, pid=pid)
    os.kill(pid, 9)
    e.run(
        "scontrol",
        "update",
        "NodeName=" + node,
        "State=DOWN",
        "Reason=InjectedVirtualOutage",
    )
    until(lambda: node not in e.inspect(jobs[c.name])[1], 7)


with ExitStack() as stack:
    assert not e.run("squeue", "-h", "-o", "%i")
    for root, hosts in ((a, ["v0001", "v0002"]), (c, ["v0003", "v0004", "v0005"])):
        root.mkdir()
        (root / "events").mkdir()
        jid = e.reserve("train-" + root.name, ",".join(hosts), len(hosts))
        jobs[root.name] = jid
        assert e.inspect(jid)[1] == hosts
        init = dict(job=jid, attempt=secrets.token_hex(12), hosts=hosts)
        if root == a:
            (root / "steps").mkdir()
            emit(
                root / "domain.json",
                dict(
                    world_size=2,
                    groups=[
                        dict(axis="DP", comm_hash="bade123456781234", ranks=[0, 1])
                    ],
                ),
            )
            init.update(
                engine="tcp",
                updates=266,
                profile=dict(
                    pause_s=cfg["start_ms"]["replace"] / 1000, profile="cpu", history=[]
                ),
            )
        else:
            init.update(tiles=tiles, context=0, start_ms=cfg["start_ms"])
        emit(root / "allocation.json", init)
        emit(
            root / "manifest.json",
            dict(
                job=jid,
                attempt=init["attempt"],
                epoch=0,
                step_receipts=root == a,
                checkpoint=str(root / "checkpoints") if root == a else None,
            ),
        )
        start(root, "cm", "/ft/tests/cm_live.py")
        if root == a:
            for r in ("0", "1"):
                start(root, "process-" + r, "/ft/tests/tcp_worker.py", r)
        else:
            start(root, "agent", "/ft/runtime/agent.py")
    ready = cfg["scene"] == "fast"
    failed, review = ("v0006", "v0007") if ready else ("v0007", "v0006")
    inv.check(failed).report("FAIL")
    inspection = inv.check(review)
    until(
        lambda: all(
            f.exists()
            for f in (
                c / "startup.json",
                a / "manager.json",
                a / "ready-0.json",
                a / "ready-1.json",
            )
        )
    )
    if ready:
        assert inv.inspect(review)
        inspection.report("PASS")
    else:
        inspection.report("REVIEW:10500")
    snapshot("initial")
    begin = time.monotonic_ns()
    window = dict(start_ns=begin, end_ns=begin + 20_000_000_000)
    for f in (Path("window.json"), a / "window.json", c / "window.json"):
        emit(f, window)
    until(lambda: time.monotonic_ns() >= begin + 3_800_000_000)
    snapshot("during")
    emit(c / "interrupt", 1)
    until(alert, 20)
    inject()
    if not ready:
        until(lambda: time.monotonic_ns() >= begin + 10_500_000_000)
        assert inv.inspect(review)
        stamp("pass", node=review)
        inspection.report("PASS")
    until(lambda: all(p.poll() == 0 for p in children.values()), 65)
    snapshot("final")
    stamp("done")
