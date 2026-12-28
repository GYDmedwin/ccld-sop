"""Controlled role ablation in the private FrontEnd, never in the parent Slurm.

Only X's placement decision and permission to negotiate its unused private
spare vary. Z is a fixed source of mandatory demand, Y an ordinary arrival.
Both CM paths consume a projection of one recorded Q1 exit, not a new fault.
"""
import json
import logging
import os
from pathlib import Path
import subprocess as sp
import sys
import time

import expand as e
import inventory
import rigid
from adapters.metastack.standby import Standby
from adapters.standby import Owner
from cluster_manager.runtime.sop import atomic_json
from cluster_manager.node_management.slurm_manager import SlurmMgr

now = time.monotonic_ns
second = 10**9
out = Path(os.environ["OUT"])
logging.disable(logging.INFO)


def read(name):
    return json.loads((out / name).read_text())


def record(event, **fields):
    with (out / "events.jsonl").open("a") as f:
        print(json.dumps(dict(event=event, mono=now(), **fields)), file=f)


def plan(arm, health, job):
    nodes = e.inspect(job)[1]
    host, spare = nodes
    root = Path("/ft/role_inputs/exit")
    (exit_row,) = [
        row for f in (root / "events").glob("*.jsonl")
        for row in map(json.loads, f.read_text().splitlines())
        if row["kind"] == "process_exit" and row.get("code") == -9
    ]
    checkpoint = json.loads((root / "save.json").read_text())
    record("incident", rank=exit_row["rank"], code=exit_row["code"],
           original=host, spare=spare, health=health, checkpoint=checkpoint)
    if arm in ("A", "E"):
        # A competent launcher can already check the host before restarting.
        target = host if health == "pass" else spare
        p = dict(action="RESTART_SAME" if target == host else "REPLACE",
                 target=[target], from_step=checkpoint)
    elif arm == "B":
        import upstream
        p = upstream.decide([host], host, spare=spare, job_id=job, rank=exit_row["rank"],
                            exit_code=exit_row["code"], health=health)
        # The common checkpoint loader supplies the saved step for A and B.
        p.update(target=p["hosts"], from_step=checkpoint)
    else:
        import semantic
        p = semantic.decide("exit", [host], [spare], health)
        assert p["common_update"] == 10 and p["rank_target"] == p["target"] * 8
    atomic_json(out / "plan.json", p)
    assert p["from_step"] == checkpoint == 8 and len(p["target"]) == 1
    (target,) = p["target"]
    assert target in nodes and (health == "pass" or host != target)
    return target


def register(job, name, active, allow):
    owned = e.inspect(job)[1]
    Path(name).mkdir()
    client = SlurmMgr(name, "", str(Path.cwd() / name / "hosts"), job)
    attempt = "role-" + job
    port = Standby(client, owned, attempt, 0)
    report = dict(attempt=attempt, epoch=0, engine="fixed_layout", size=len(active))
    return Owner(port, rigid.Pool(client, active), report, allow, record)


def submit(unit):
    args = ["salloc", "--no-shell", "--hold", "--no-kill", "--time=00:03:00",
            "--partition=emulated", "--job-name=normal-y", "-N1", "-n1",
            "--gres=gpu:8", "--mem=1024M", "-c1", f"--comment=WORK5:{unit}:0:100000"]
    with (out / "arrival.log").open("w") as f:
        proc = sp.Popen(args, stdout=f, stderr=sp.STDOUT)
    for _ in range(100):
        job = e.run("squeue", "-h", "-n", "normal-y", "-o", "%i")
        if job.isdecimal():
            return proc, job
        if proc.poll() not in (None, 0):
            break
        time.sleep(.02)
    raise RuntimeError("missing ordinary job")


def trial(case):
    e.isolate()
    e.gpu = True
    arm, health, rep = case.split("-")
    assert arm in "ABCDE" and health in ("pass", "fail")
    x = e.reserve("train-x", "v0001,v0002", 2)
    z_hosts = ["v0004", "v0005"]
    z = e.reserve("train-z", ",".join(z_hosts), 2)
    assert e.inspect(x)[1] == ["v0001", "v0002"] and e.inspect(z)[1] == z_hosts
    assert inventory.enroll() == ["v0003"]
    workers = {k: sp.Popen([sys.executable, "-B", "/ft/worker.py", k]) for k in "xyz"}
    target = plan(arm, health, x)
    # All arms protect Z with one public unit. No release of X's old host
    # within this short window, including after a passing check in arm B.
    register(z, "train-z", z_hosts, False)
    owner = None
    if arm in ("D", "E") and target == "v0001":
        owner = register(x, "train-x", [target], True)
    deadline = now() + 40 * second
    while not all((out / f"ready-{k}.json").is_file() for k in workers):
        if now() > deadline or any(p.poll() is not None for p in workers.values()):
            raise RuntimeError("warmup")
        time.sleep(.05)
    # The comparison begins after planning. It measures useful CPU work
    # on a shared executor, not real accelerator restart time or control cost.
    start = now()
    end = start + 14 * second
    def go(k, node):
        record("go", key=k, host=node)
        atomic_json(out / f"go-{k}.json", dict(host=node, end_ns=end))

    go("x", target)
    time.sleep(.5)
    arrival = now()
    sub, y = submit(int(read("ready-y.json")["unit_us"]))
    record("ordinary", job=y)
    y_started = rigid_reply = None
    while now() < end:
        if rigid_reply is None and now() - start >= 6 * second:
            # This job and its control path are identical in every arm.
            rigid_reply = rigid.run(z, z_hosts, "train-z", Path("rigid"))
            atomic_json(out / "receipt.json", rigid_reply)
            assert e.inspect(z)[1] == rigid_reply["allocation"]
            go("z", ",".join(rigid_reply["allocation"]))
        if not y_started:
            if owner:
                owner.poll(lambda: False)
            # The site inspector runs independently of consent. A released
            # allocation cannot be placed until idle and rechecked.
            for line in e.run("scontrol", "-o", "-d", "show", "nodes").splitlines():
                entry = e.fields(line)
                if entry.get("Comment") != "SOP2/SUSPECT/0":
                    continue
                name = entry["NodeName"]
                if inventory.inspect(name):
                    check = inventory.check(name)
                    ok = inventory.inspect(name)
                    reply = check.report("PASS" if ok else "FAIL")
                    record("inspection", node=name, generation=check.generation, ok=ok, reply=reply)
            status = e.fields(e.run("scontrol", "-o", "show", "job", y))
            if status["JobState"] == "RUNNING":
                node = status["NodeList"]
                assert node not in e.inspect(x)[1] + e.inspect(z)[1]
                assert inventory.state(node)["GresUsed"].split("(")[0] == "gpu:8"
                assert sub.wait(timeout=5) == 0
                y_started = now()
                go("y", node)
            else:
                assert status["JobState"] == "PENDING"
        time.sleep(.05)
    if not y_started:
        assert e.run("squeue", "-h", "-j", y, "-o", "%T") == "PENDING"
        go("y", None)
    assert rigid_reply and rigid_reply["resumed_ns"] < end
    for p in workers.values():
        assert p.wait(timeout=6) == 0
    counts = {k: read(f"done-{k}.json")["updates"] for k in workers}
    assert counts["x"] > 0 and counts["z"] > 0
    assert bool(counts["y"]) == bool(y_started)
    result = dict(case=case, arm=arm, health=health, rep=rep, target=target,
                  start_ns=start, end_ns=end, arrival_ns=arrival, y_start_ns=y_started,
                  ordinary_wait_s=((y_started or end) - arrival)/second,
                  censored=not y_started, hard_wait_s=rigid_reply["wait_s"],
                  jobs={k: e.run("scontrol", "-o", "show", "job", job)
                        for k, job in (("x", x), ("y", y), ("z", z))},
                  counts=counts, updates=sum(counts.values()))
    atomic_json(out / "result.json", result)
    print("RESULT", case, target, counts, rigid_reply["wait_s"], flush=True)


if __name__ == "__main__":
    trial(sys.argv[1])
