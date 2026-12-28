"""Change the live contenders between expression of interest and PASS."""

from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import expand
import inventory
import rigid
from trial import A, B, BASE, Shared, Sharing, SlurmMgr, actor, choose, read


def wait_for(get):
    end = time.monotonic() + 8
    while time.monotonic() < end:
        item = get()
        if item:
            return item
        time.sleep(0.04)
    raise TimeoutError("queue observation")


def ordinary(stream):
    # Q3.2 normal-job admission. A held job carries an existing WORK5 estimate.
    submit = subprocess.Popen(
        [
            "salloc",
            "--no-shell",
            "--hold",
            "--no-kill",
            "--time=00:03:00",
            "--partition=emulated",
            "--job-name=normal-d",
            "--comment=WORK5:37035:0:448",
            "-N1",
            "-n1",
            "--gres=gpu:8",
            "--mem=1024M",
            "-c1",
        ],
        stdout=stream,
        stderr=subprocess.STDOUT,
    )
    job = wait_for(lambda: expand.run("squeue", "-h", "-n", "normal-d", "-o", "%i"))
    assert (
        job.isdecimal()
        and expand.run("squeue", "-h", "-j", job, "-o", "%T") == "PENDING"
    )
    return job, submit


def probe(case, out):
    logging.disable(logging.INFO)
    expand.isolate()
    expand.gpu = True
    job = expand.reserve("mixed", ",".join(A), 2)
    b = expand.reserve("rigid", ",".join(B), 2)
    check = inventory.check("v0005")
    client = SlurmMgr("mixed", "", str(Path.cwd() / "hosts"), job)
    m = actor(rigid.Pool(client, A), "before")
    p = m.ctx.sop_planner
    (source,) = {
        p.view.instances[r["fault_rank"]]["host"] for r in p.last_health["repairs"]
    }
    (rail,) = {r["primary"] for r in p.last_health["repairs"]}
    s = Sharing(
        p,
        Shared(client, A, p.view.attempt, 0),
        job,
        dual=True,
        budget_ms=90000,
        profile=dict(
            profile=f"rail{rail}",
            bottleneck_host=source,
            history=read(BASE / "history.json"),
        ),
    )

    # End this probe at the offer. A never accepts a grant or claims a restart.
    def unreachable(_):
        raise AssertionError("no execution in the pre-grant probe")

    try:
        s.bind_checkpoint(unreachable, unreachable)
        plan = choose(m, s)
        assert plan["action"] == "CONTINUE" and s.stage == "QUEUED" and not s.grant
        info = dict(
            job=job, request=s.move.request_id, case=case, estimate=p.last_benefit
        )
        with ThreadPoolExecutor(max_workers=1) as pool, (out / "submit.log").open(
            "w"
        ) as stream:
            if case == "ordinary":
                d, child = ordinary(stream)
                info["ordinary"] = d
            elif case == "need":
                future = pool.submit(rigid.run, b, B, "rigid", Path("rigid"))
                wait_for(
                    lambda: expand.run("squeue", "-h", "-j", b, "-o", "%k").startswith(
                        "QUEUED:"
                    )
                )
            else:
                assert case == "alone"
            assert inventory.inspect("v0005")
            info["pass_state"] = check.report("PASS")
            info["status"] = s.port.status(s.move)
            if case == "ordinary":
                assert child.wait(timeout=10) == 0
                info["ordinary_receipt"] = expand.inspect(d)
            elif case == "need":
                info["rigid"] = future.result(timeout=15)
            # Only withdraw after observing who actually obtained the node.
            s.cancel("end_of_probe")
            info["original"] = expand.inspect(job)
            (out / "probe.json").write_text(json.dumps(info, indent=2) + "\n")
            print("CHECKED", case, info["status"], info["pass_state"])
    finally:
        s.close()
        shutil.copyfile(s.log, out / "before-capacity.jsonl")


if __name__ == "__main__":
    probe(sys.argv[1], Path(os.environ["OUT"]))
