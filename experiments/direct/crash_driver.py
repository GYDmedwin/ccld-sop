"""Measure the actual batch exit and node return in a single private controller."""

from pathlib import Path
import secrets
import time

import expand as e
from neutral import atomic_json


def state(job):
    raw = e.fields(e.run("scontrol", "-o", "show", "job", job))
    assert (raw["JobId"], raw["JobName"], raw["BatchFlag"]) == (job, "train-a", "1")
    return {
        k: raw[k]
        for k in (
            "JobId",
            "JobName",
            "BatchFlag",
            "JobState",
            "ExitCode",
            "NodeList",
            "NumNodes",
            "Restarts",
            "StartTime",
            "EndTime",
        )
    }


def nodes():
    rows = e.run("scontrol", "-o", "-d", "show", "nodes").splitlines()
    return {
        row["NodeName"]: [
            row["State"],
            row["GresUsed"].split("(")[0],
            row.get("Comment"),
        ]
        for row in map(e.fields, rows)
    }


def main():
    from base_work import cfg, stamp

    e.isolate()
    hosts = ["v0001", "v0002"]
    root = Path.cwd() / "a"
    root.mkdir()
    assert cfg["arm"] in ("plain", "latest", "usable", "confirm")
    program = "exec python3 -B -u /ft/tests/retry.py " + cfg["arm"]
    job = e.run(
        "sbatch",
        "--parsable",
        "--no-requeue",
        "--no-kill",
        "--time=00:03:00",
        "--partition=emulated",
        "--job-name=train-a",
        "-N2",
        "-n2",
        "--ntasks-per-node=1",
        "-c1",
        "-w",
        ",".join(hosts),
        "--mem=1024M",
        "--gres=gpu:8",
        "--output=" + str(root / "batch.log"),
        "--wrap=" + program,
    )
    assert job.isdecimal()
    stamp("submitted", job=job)
    deadline = time.monotonic() + 120
    announced = False
    observed = None
    # Both FAILED and COMPLETED are measurements. Do not map private batch
    # failures to a failure of the enclosing experiment or retry a case.
    while time.monotonic() < deadline:
        record = state(job)
        if observed != record["JobState"]:
            observed = record["JobState"]
            stamp("batch_state", receipt=record)
        if observed == "RUNNING" and not announced:
            assert e.inspect(job)[1] == hosts
            stamp("snapshot", phase="initial", jobs={"a": record}, nodes=nodes())
            window = dict(start_ns=time.monotonic_ns())
            atomic_json(Path("window.json"), window)
            atomic_json(root / "window.json", window)
            atomic_json(
                root / "allocation.json",
                dict(
                    job=job,
                    attempt=secrets.token_hex(12),
                    epoch=0,
                    hosts=hosts,
                    updates=28,
                    delay_ms=0,
                ),
            )
            announced = True
        if observed in (
            "COMPLETED",
            "FAILED",
            "CANCELLED",
            "TIMEOUT",
            "NODE_FAIL",
            "OUT_OF_MEMORY",
            "BOOT_FAIL",
            "PREEMPTED",
        ):
            snapshot = nodes()
            if len(snapshot) == 4 and all(
                row[:2] == ["IDLE", "gpu:0"] for row in snapshot.values()
            ):
                if not announced:
                    atomic_json(Path("window.json"), {"start_ns": None})
                stamp(
                    "batch_exit",
                    job=job,
                    state=observed,
                    exitcode=record["ExitCode"],
                    batch=record["BatchFlag"],
                    receipt=record,
                )
                stamp("snapshot", phase="final", jobs={"a": record}, nodes=snapshot)
                stamp("done")
                return
        time.sleep(0.09)
    raise TimeoutError((state(job), nodes()))


if __name__ == "__main__":
    main()
