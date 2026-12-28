"""Two equal hard-risk jobs. Only submit input loads and native health events."""

from contextlib import ExitStack
from pathlib import Path
import secrets, time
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
)


def interrupt(key):
    # Re-use the original injector's PID, executable and allocation checks.
    folder = Path.cwd() / key
    if not alert(folder):
        return False
    assert children[key + "agent"].poll() is None
    inject(folder)
    return True


def trial(stack):
    measured = read(Path("/result/calibrate/measured.json"))
    placement = {"a": "v0008", "c": "v0007"}
    pool = sorted(placement.values())
    for i, folder in enumerate([a, c]):
        key = folder.name
        folder.mkdir()
        (folder / "events").mkdir()
        active = [f"v{n:04d}" for n in range(i * 3 + 1, i * 3 + 4)]
        reserved = [placement[key]] if cfg["private"][key] else []
        if reserved:
            pool.remove(reserved[0])
        hosts = active + reserved
        j = jobs[key] = e.reserve("train-" + key, ",".join(hosts), len(hosts))
        assert e.inspect(j)[1] == hosts
        init = dict(
            job=j,
            hosts=active,
            attempt=secrets.token_hex(12),
            tiles=1,
            context=0,
            start_ms=cfg["start_ms"],
            lendable=bool(cfg["allow"] and reserved),
        )
        emit(folder / "allocation.json", init)
        emit(
            folder / "manifest.json",
            dict(
                job=j,
                attempt=init["attempt"],
                epoch=0,
                step_receipts=False,
                checkpoint=None,
            ),
        )
        start(folder, "cm", "/ft/tests/manager.py")
        start(folder, "agent", "/ft/runtime/agent.py")
    until(lambda: all((p / "registered.json").exists() for p in (a, c)))
    for host in pool:
        assert inv.inspect(host)
        inspection = inv.check(host)
        inspection.report("PASS")
    snapshot("initial")
    begin = now() + 300_000_000
    windows = dict(start_ns=begin, end_ns=begin + cfg["window_ms"] * 1_000_000)
    # Let pending jobs drain beyond the fixed measurement horizon.
    emit(
        Path("window.json"),
        dict(windows, end_ns=begin + 80_000_000_000, measure_ns=windows["end_ns"]),
    )
    until(lambda: now() >= begin)
    for p in (a, c):
        emit(p / "window.json", windows)
    stamp("begin")
    sent = set()
    killed = set()
    finished = set()
    checks = {}
    retries = {}
    failed = False
    labels = {"a": ["acm", "aagent"], "c": ["ccm", "cagent"]}
    labels.update({k: [k + "submit", k + "run"] for k in cfg["arrivals"]})

    def progress():
        nonlocal failed
        ms = (now() - begin) / 1e6
        for key, at in cfg["faults"].items():
            if ms >= at and key not in sent:
                emit(Path(key) / "interrupt", 1)
                stamp("interrupt", key=key)
                sent.add(key)
            if key in sent and key not in killed and interrupt(key):
                killed.add(key)
        for key, (at, steps) in cfg["arrivals"].items():
            if ms >= at and key not in jobs:
                normal(stack, measured, key, steps)
        for key, names in labels.items():
            if key not in finished and all(
                n in children and children[n].poll() == 0 for n in names
            ):
                complete(key)
                finished.add(key)
        e.run("scontrol", "update", "NodeName=v0013", "Comment=SOP2:PULSE")
        for key in cfg["arrivals"]:
            if key in jobs and key + "run" not in children:
                ordinary_if_running(key)
        listing = nodes()
        for host, n in listing.items():
            if n.get("Comment") == "SOP2/SUSPECT/0" or (
                host in retries and ms >= retries[host]
            ):
                assert inv.inspect(host)
                retries.pop(host, None)
                inspection = inv.check(host)
                inspection.report("REVIEW:750")
                checks[host] = ((now() - begin) / 1e6 + 750, inspection)
                stamp("check", node=host, native=n["State"], gres=n["GresUsed"])
        for host, (due, inspection) in list(checks.items()):
            if ms < due:
                continue
            assert inv.inspect(host)
            bad = cfg["fail_once"] and "b" in finished and not failed
            if bad:
                failed = True
                retries[host] = ms + 1200
            stamp(
                "test",
                node=host,
                result="FAIL" if bad else "PASS",
                native=inv.state(host)["State"],
            )
            inspection.report("FAIL" if bad else "PASS")
            del checks[host]
        if (
            finished == set(labels)
            and not checks
            and not retries
            and all(state(j)["JobState"] == "COMPLETED" for j in jobs.values())
        ):
            return all(
                n["State"] in ("IDLE", "DOWN")
                and n.get("Comment", "").split("/")[1:2] in ([], ["READY"])
                for n in listing.values()
            )
        time.sleep(0.058)
        return False

    until(progress, 105)
    assert killed == set(cfg["faults"]) and failed == cfg["fail_once"]
    snapshot("final")
    stamp("done")


with ExitStack() as stack:
    base_work.stack = stack
    assert not e.run("squeue", "-h", "-o", "%i")
    if cfg["scene"] == "calibrate":
        calibrate()
    else:
        trial(stack)
