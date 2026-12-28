"""Asynchronous inputs, health tests and job lifecycle only. Never choose a winner."""

from contextlib import ExitStack
import ctypes as C
from functools import lru_cache
import json, os, sys, time, secrets, subprocess as sp
from pathlib import Path
import base_work
from base_work import (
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
    inject,
    alert,
)
from pair import spawn, wait, joined, launch_new

b = Path.cwd() / "b"
out = Path(os.environ["OUT"])
now = time.monotonic_ns
spare = "v0006"


def state(job):
    r = e.fields(e.run("scontrol", "-o", "show", "job", job))
    assert r["JobId"] == job
    return {
        k: r.get(k)
        for k in (
            "JobId",
            "JobName",
            "JobState",
            "NodeList",
            "StartTime",
            "Restarts",
            "Comment",
        )
    }


def nodes():
    return {
        n["NodeName"]: n
        for n in (
            e.fields(line)
            for line in e.run("scontrol", "-d", "-o", "show", "nodes").splitlines()
        )
    }


def snapshot(phase):
    stamp(
        "snapshot",
        phase=phase,
        jobs={k: state(j) for k, j in jobs.items()},
        nodes={
            k: [n["State"], n["GresUsed"].split("(")[0], n.get("Comment")]
            for k, n in nodes().items()
        },
    )


@lru_cache(maxsize=1)
def native():
    e.isolate()
    (lib,) = list(e.D.glob("usr/lib*/slurm/libslurmfull.so"))
    api = C.CDLL(str(lib), mode=C.RTLD_GLOBAL, use_errno=True)
    api.slurm_init.restype = None
    api.slurm_init(os.fsencode(os.environ["SLURM_CONF"]))
    return api


def complete(key):
    # salloc --no-shell. Use the same completion API as salloc on normal exit.
    e.isolate()
    j = jobs[key]
    receipt = state(j)
    assert receipt["JobState"] == "RUNNING" and receipt["JobName"] == (
        "normal-" + key if key in ("b", "d") else "train-" + key
    )
    stamp("finished", key=key, job=j, receipt=receipt)
    if native().slurm_complete_job(C.c_uint32(int(j)), C.c_uint32(0)) != 0:
        raise OSError(C.get_errno(), "private allocation completion")


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def calibrate():
    # Independent timing probe. Two successive placements in a three-node
    # allocation. No queue, deployment action or knowledge of later scenarios.
    a.mkdir()
    hosts = ["v0001", "v0002", "v0003"]
    j = jobs["a"] = e.reserve("train-a", ",".join(hosts), 3)
    assert e.inspect(j)[1] == hosts
    attempt = secrets.token_hex(12)
    emit(
        a / "allocation.json",
        dict(job=j, attempt=attempt, epoch=0, hosts=hosts[:2], updates=40, delay_ms=0),
    )
    emit(a / "window.json", {})
    joined(a, spawn(a))
    new = launch_new(
        a,
        dict(
            job=j,
            attempt=attempt,
            epoch=1,
            hosts=[hosts[0], hosts[2]],
            request="profile",
            checkpoint=40,
        ),
        80,
    )
    joined(a / "next", new)

    def clocks(d):
        return [
            max(x["mono"] for x in pair)
            for pair in zip(
                *[
                    [x for x in rows(d / f"worker-{r}.jsonl") if x["event"] == "update"]
                    for r in [0, 1]
                ]
            )
        ]

    pre, post = clocks(a), clocks(a / "next")
    assert len(pre) == len(post) == 40

    def rate(times):
        return 32 * 6 * 1e9 / (times[-1] - times[-33])

    sample = dict(
        kind="replacement",
        profile="encoder1",
        attempt=attempt,
        before_tps=rate(pre),
        after_tps=rate(post),
        pause_s=(post[0] - pre[-1]) / 1e9,
    )
    complete("a")
    b.mkdir()
    jobs["b"] = e.reserve("normal-b", "v0005", 1)
    emit(b / "demand.json", dict(job=jobs["b"], tiles=1, max_steps=26))
    emit(Path("window.json"), dict(end_ns=now() + 25_000_000_000))
    mark = now()
    sp.run([sys.executable, "-B", "/ft/runtime/ordinary.py", str(b)], check=True)
    data = rows(b / "worker.jsonl")
    updates = [x for x in data if x["event"] == "step"]
    assert len(updates) == 26
    boot = round((next(x["ns"] for x in data if x["event"] == "ready") - mark) / 1e6)
    us = round((updates[-1]["ns"] - updates[1]["ns"]) / 24e3)
    complete("b")
    until(lambda: all(state(job)["JobState"] == "COMPLETED" for job in jobs.values()))
    profile = dict(history=[sample], profile="encoder1")
    emit(out / "measured.json", dict(profile=profile, ordinary_us=us, boot_ms=boot))
    stamp("calibration", **sample, boot_ms=boot, ordinary_us=us)
    stamp("launch", mono_start=mark)


def normal(stack, measurement, key, cap):
    b = Path.cwd() / key
    b.mkdir()
    job_name = "normal-" + key
    args = [
        "salloc",
        "--no-shell",
        "--hold",
        "--no-kill",
        "--time=00:03:00",
        "--partition=emulated",
        "--job-name=" + job_name,
        f'--comment=WORK5:{measurement["ordinary_us"]}:{measurement["boot_ms"]}:{cap}',
        "-N1",
        "-n1",
        "--gres=gpu:8",
        "--mem=1024M",
        "-c1",
    ]
    f = stack.enter_context((b / "submit.log").open("x"))
    stamp("arrival", key=key)
    launcher = sp.Popen(args, stdout=f, stderr=sp.STDOUT)
    children[key + "submit"] = launcher

    def queued():
        j = e.run("squeue", "-h", "-n", job_name, "-o", "%i")
        if j.isdecimal():
            jobs[key] = j
        return key in jobs

    until(queued, 8)
    emit(b / "demand.json", dict(job=jobs[key], max_steps=cap, tiles=1))
    stamp("queued", key=key, receipt=state(jobs[key]))


def ordinary_if_running(key):
    b = Path.cwd() / key
    j = jobs[key]
    receipt = state(j)
    if receipt["JobState"] == "PENDING":
        return
    assert receipt["JobState"] == "RUNNING"
    node = receipt["NodeList"]
    n = inv.state(node)
    assert (n["State"], n["Comment"], n["GresUsed"].split("(")[0]) == (
        "ALLOCATED",
        "SOP2/LENT/" + j,
        "gpu:8",
    )
    stamp("ordinary_start", key=key, receipt=receipt)
    start(b, "run", "/ft/runtime/ordinary.py", str(b))


def trial(stack):
    history = read(Path("/result/calibrate/measured.json"))
    for root, hosts in ((a, ["v0001", "v0002"]), (c, ["v0003", "v0004", "v0005"])):
        root.mkdir()
        (root / "events").mkdir()
        j = jobs[root.name] = e.reserve(
            "train-" + root.name, ",".join(hosts), len(hosts)
        )
        assert e.inspect(j)[1] == hosts
        init = dict(job=j, attempt=secrets.token_hex(12), hosts=hosts)
        if root == a:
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
                epoch=0,
                updates=560,
                delay_ms=cfg["delay_ms"],
                profile=history["profile"],
            )
        else:
            init.update(tiles=1, context=0, start_ms=cfg["start_ms"])
        emit(root / "allocation.json", init)
        emit(
            root / "manifest.json",
            dict(
                job=j,
                attempt=init["attempt"],
                epoch=0,
                step_receipts=root == a,
                checkpoint=str(root / "checkpoints") if root == a else None,
            ),
        )
        start(
            root, "cm", "/ft/tests/manager.py" if root == a else "/ft/tests/cm_live.py"
        )
        if root == c:
            start(root, "agent", "/ft/runtime/agent.py")
    inv.check("v0007").report("FAIL")
    inspection = inv.check(spare)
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
    begin = now() + 350_000_000
    if cfg["ready_ms"]:
        inspection.report("REVIEW:" + str(cfg["ready_ms"] + 350))
    else:
        assert inv.inspect(spare)
        inspection.report("PASS")
    snapshot("initial")
    window = dict(start_ns=begin, end_ns=begin + 60_000_000_000)
    emit(Path("window.json"), window)
    until(lambda: now() >= begin)
    emit(a / "window.json", window)
    emit(c / "window.json", dict(window, end_ns=begin + cfg["c_end_ms"] * 1_000_000))
    stamp("begin")
    interrupted = killed = failed = False
    finished = set()
    normal_jobs = cfg["arrivals"]
    labels_by_key = {"a": ["acm"], "c": ["ccm", "cagent"]}
    for k in normal_jobs:
        labels_by_key[k] = [k + "submit", k + "run"]
    outstanding_return = set()
    checks = {spare: (cfg["ready_ms"], inspection)} if cfg["ready_ms"] else {}
    retries = {}

    def progress():
        nonlocal interrupted, killed, failed
        ms = (now() - begin) / 1e6
        if ms >= cfg["interrupt_ms"] and not interrupted:
            emit(c / "interrupt", 1)
            stamp("interrupt")
            interrupted = True
        if interrupted and not killed and alert():
            inject()
            killed = True
        for key, (at, cap) in normal_jobs.items():
            if ms >= at and key not in jobs:
                normal(stack, history, key, cap)
        for key, labels in labels_by_key.items():
            if key not in finished and all(
                k in children and children[k].poll() == 0 for k in labels
            ):
                complete(key)
                finished.add(key)
        e.run("scontrol", "update", "NodeName=" + spare, "Comment=SOP2:PULSE")
        for key in normal_jobs:
            if key in jobs and key + "run" not in children:
                ordinary_if_running(key)
        # The health agent sees all native idle slots. No knowledge of
        # contender type, outcome or address of the node a job might release.
        pool = nodes()
        for host, n in pool.items():
            if n.get("Comment") == "SOP2/SUSPECT/0" or (
                host in retries and ms >= retries[host]
            ):
                assert inv.inspect(host)
                outstanding_return.add(host)
                retries.pop(host, None)
                inspection = inv.check(host)
                inspection.report("REVIEW:750")
                checks[host] = ((now() - begin) / 1e6 + 750, inspection)
                stamp("check", node=host, native=n["State"], gres=n["GresUsed"])
        for host, (due, inspection) in list(checks.items()):
            if ms < due:
                continue
            assert inv.inspect(host)
            bad = cfg["fail_once"] and not failed and host in outstanding_return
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
            finished == set(labels_by_key)
            and not checks
            and not retries
            and all(state(j)["JobState"] == "COMPLETED" for j in jobs.values())
        ):
            return all(
                x["State"] in ("IDLE", "DOWN")
                and x.get("Comment", "").split("/")[1:2]
                in ([], ["READY"], ["QUARANTINED"])
                for x in pool.values()
            )
        time.sleep(0.08)
        return False

    until(progress, 124)
    assert killed and failed == cfg["fail_once"]
    snapshot("final")
    stamp("done")


with ExitStack() as stack:
    base_work.stack = stack
    assert not e.run("squeue", "-h", "-o", "%i")
    if cfg["scene"] == "calibrate":
        calibrate()
    else:
        trial(stack)
