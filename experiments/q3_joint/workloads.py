"""Generate training load, faults and health results. No placement of recovery work."""

from contextlib import ExitStack
from pathlib import Path
import ctypes, json, secrets, time
import base_work
from lab import (
    e,
    inv,
    children,
    jobs,
    a,
    c,
    cfg,
    stamp,
    until,
    read,
    emit,
    start,
    alert,
    inject,
    normal,
    ordinary_if_running,
    snapshot,
    complete,
    state,
    nodes,
    calibrate,
    now,
    native,
)


def training(k, hosts, profile):
    folder = Path.cwd() / k
    folder.mkdir()
    (folder / "events").mkdir()
    private = k == "c" and cfg.get("private", False)
    owned = hosts + (["v0009"] if private else [])
    j = jobs[k] = e.reserve("train-" + k, ",".join(owned), len(owned))
    assert e.inspect(j)[1] == owned
    init = dict(job=j, attempt=secrets.token_hex(12), hosts=hosts)
    if k == "a":
        init.update(
            engine="tcp",
            epoch=0,
            updates=cfg["updates"],
            delay_ms=112,
            profile=profile,
            budget_ms=60000,
        )
        emit(
            folder / "domain.json",
            dict(
                world_size=2,
                groups=[dict(axis="DP", comm_hash="bade123456781234", ranks=[0, 1])],
            ),
        )
    else:
        init.update(
            tiles=1,
            context=0,
            start_ms=cfg["start_ms"],
            lendable=private,
            handoff_s=10,
            budget_ms=1600 if cfg.get("inspect_ms") else 30000,
        )
        if cfg.get("pause") == k:
            (folder / "block-launch").touch()
    emit(folder / "allocation.json", init)
    emit(
        folder / "manifest.json",
        dict(
            job=j,
            attempt=init["attempt"],
            epoch=0,
            step_receipts=k == "a",
            checkpoint=str(folder / "checkpoints") if k == "a" else None,
        ),
    )
    start(folder, "cm", "/ft/tests/manager.py")
    if k != "a":
        start(folder, "agent", "/ft/runtime/agent.py")
    return folder


def cancel_pending():
    # Only our own pending ordinary job, inside the private controller.
    e.isolate()
    j = jobs["b"]
    before = state(j)
    assert before["JobName"] == "normal-b" and before["JobState"] == "PENDING"
    p = children.pop("bsubmit")
    assert (
        native().slurm_kill_job(
            ctypes.c_uint32(int(j)), ctypes.c_uint16(9), ctypes.c_uint16(0)
        )
        == 0
    )
    rc = p.wait(8)
    assert state(j)["JobState"] == "CANCELLED"
    stamp("withdraw", job=j, receipt=state(j), rc=rc)


def trial(stack):
    measured = read(Path("/result/calibrate/measured.json"))
    training("h", ["v0003", "v0004", "v0005"], None)
    training("c", ["v0006", "v0007", "v0008"], None)
    if cfg.get("tcp"):
        training("a", ["v0001", "v0002"], measured["profile"])
    labels = {k: ([k + "cm"] if k == "a" else [k + "agent", k + "cm"]) for k in jobs}
    labels.update({k: [k + "submit", k + "run"] for k in cfg["arrivals"]})
    ready = [Path(k) / "registered.json" for k in ("h", "c")]
    if "a" in jobs:
        ready.extend(
            a / name for name in ("manager.json", "ready-0.json", "ready-1.json")
        )
    until(lambda: all(p.exists() for p in ready))
    host = "v0010"
    assert inv.inspect(host)
    inspection = inv.check(host)
    checks = {}
    if cfg.get("inspect_ms"):
        inspection.report("REVIEW:" + str(cfg["inspect_ms"]))
        checks[host] = (cfg["inspect_ms"], inspection)
    else:
        inspection.report("PASS")
    snapshot("initial")
    begin = now() + 300_000_000
    window = dict(start_ns=begin, end_ns=begin + 95_000_000_000)
    emit(Path("window.json"), window)
    until(lambda: now() >= begin)
    for k in jobs:
        end = begin + cfg["end"][k] * 1_000_000 if k != "a" else window["end_ns"]
        emit(Path(k) / "window.json", dict(window, end_ns=end))
    stamp("begin")
    sent, killed, finished = set(), set(), set()
    origin = None if cfg.get("after_first") else begin

    def progress():
        nonlocal origin
        ms = (now() - begin) / 1e6
        if origin is None:
            trigger = Path(cfg["after_first"]) / "worker.jsonl"
            if trigger.is_file():
                for line in trigger.read_text().splitlines(True):
                    if not line.endswith("\n"):
                        break
                    row = json.loads(line)
                    if row["event"] == "step":
                        assert row["step"] == 1
                        origin = row["ns"]
                        stamp("first_update", key=cfg["after_first"], commit=origin)
                        break
        for k, at in cfg["faults"].items():
            if (
                origin is not None
                and now() >= origin + at * 1_000_000
                and k not in sent
            ):
                emit(Path(k) / "interrupt", 1)
                stamp("interrupt", key=k)
                sent.add(k)
            folder = Path.cwd() / k
            if k in sent and k not in killed and alert(folder):
                assert children[k + "agent"].poll() is None
                inject(folder)
                killed.add(k)
        for k, (at, cap) in cfg["arrivals"].items():
            if ms >= at and k not in jobs:
                normal(stack, measured, k, cap)
        for k, names in labels.items():
            if k not in finished and all(
                n in children and children[n].poll() == 0 for n in names
            ):
                complete(k)
                finished.add(k)
        e.run("scontrol", "update", "NodeName=v0013", "Comment=SOP2:PULSE")
        for k in cfg["arrivals"]:
            if k in jobs and k not in finished and k + "run" not in children:
                ordinary_if_running(k)
        listing = nodes()
        for host, n in listing.items():
            if n.get("Comment") == "SOP2/SUSPECT/0":
                assert inv.inspect(host)
                inspection = inv.check(host)
                initial = host == "v0009" and "b" not in finished
                delay = cfg.get("review_ms", 750) if initial else 750
                inspection.report("REVIEW:" + str(delay))
                checks[host] = ((now() - begin) / 1e6 + delay, inspection)
                stamp(
                    "check",
                    node=host,
                    native=n["State"],
                    gres=n["GresUsed"],
                    delay=delay,
                )
        if cfg.get("cancel") and "b" not in finished and "v0009" in checks:
            cancel_pending()
            finished.add("b")
        for host, (due, inspection) in list(checks.items()):
            if ms < due:
                continue
            assert inv.inspect(host)
            stamp("test", node=host, result="PASS", native=inv.state(host)["State"])
            inspection.report("PASS")
            del checks[host]
        if (
            finished == set(labels)
            and not checks
            and all(
                state(j)["JobState"] in ("COMPLETED", "CANCELLED")
                for j in jobs.values()
            )
        ):
            return all(
                n["State"] in ("IDLE", "DOWN")
                and n.get("Comment", "").split("/")[1:2] in ([], ["NORMAL"], ["READY"])
                for n in listing.values()
            )
        time.sleep(0.060)
        return False

    until(progress, 122)
    assert killed == set(cfg["faults"])
    snapshot("final")
    stamp("done")


with ExitStack() as stack:
    base_work.stack = stack
    assert not e.run("squeue", "-h", "-o", "%i")
    if cfg["scene"] == "calibrate":
        calibrate()
    else:
        trial(stack)
