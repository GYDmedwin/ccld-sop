"""Inject only into this experiment's local adapters and rank evidence."""

import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

from adapters.metastack.late import LateEvidence
from adapters.metastack.health import ReleaseInspector
from base_work import e, emit, jobs, read, stamp, until, inv
from pair import spawn, wait, joined
from station import IncidentDesk, folder, drain
from inspector import VirtualProbe


def archive(watch):
    return LateEvidence(watch.desk, watch.scope, watch.root)


def capture(root, workers, scope):
    # Hold these samples off the old Job's normal observation stream.
    data = []
    for i, pid in enumerate(workers):
        data.append(
            dict(
                event="port_error",
                id=81,
                rank=i,
                peer=1 - i,
                instance=f"{scope[1]}-{i}",
                pid=pid,
                nic="sim_rdma0",
                port=1,
                qp=0,
                code=10,
                vendor_err=0,
                observed_ns=time.time_ns(),
                job=scope[0],
                attempt=scope[1],
                epoch=scope[2],
            )
        )
    emit(root / "delayed.json", data)


def reuse(complete, state):
    from supervisor import registration

    until(lambda: state(jobs["a"])["JobState"] == "COMPLETED", 10)
    old = Path.cwd() / "a"
    samples = read(old / "delayed.json")
    desk = IncidentDesk(folder)
    (key,) = desk.cases
    scope = tuple(read(old / "job-link.json")["scope"])
    late = LateEvidence(desk, scope, old)
    assert desk.case_status(key)["closed"]
    # Another real training allocation now owns one of the two old hosts.
    root, new, lookup = registration("holder", ["v0002", "v0009"])
    emit(
        root / "allocation.json",
        dict(read(root / "allocation.json"), updates=90, faults=0),
    )
    procs = spawn(root)
    manager = None
    try:
        workers = wait(root, procs, "ready")
        with (root / "control.log").open("a") as log:
            manager = sp.Popen(
                [sys.executable, "-B", "-u", "/ft/tests/managed.py"],
                env=dict(os.environ, DEST=str(root)),
                stdout=log,
                stderr=sp.STDOUT,
            )
        until(lambda: (root / "online.json").exists() or manager.poll() is not None, 15)
        assert manager.poll() is None
        emit(root / "window.json", {})
        until(lambda: (read(root / "job-link.json")["common"] or 0) >= 3, 10)
        for sample in samples:
            with (old / f"rdma-{sample['rank']}.jsonl").open("a") as out:
                for row in (
                    dict(sample, epoch=1, id=82),
                    dict(sample, observed_ns=time.time_ns(), id=83),
                    sample,
                    sample,
                ):
                    print(json.dumps(row), file=out)
        findings = late.collect()
        stamp("late_samples", findings=findings)
        assert len(findings) == 2 and not desk.case_status(key)["closed"]
        host_keys = {f["host"]: k for k, f in findings.items()}
        registry = {new: (root, lookup)}
        tickets = late.route(e, registry)
        idle, busy = (tickets[host_keys[h]] for h in ("v0001", "v0002"))
        drain(desk)
        assert sorted(desk.case_status(key)["pending"]["device"]) == sorted(
            [idle, busy]
        )
        stamp(
            "linked",
            case=key,
            held=new,
            idle=idle,
            busy=busy,
            status=desk.case_status(key),
        )
        # Restart the station and replay the exact same old streams.
        desk = IncidentDesk(folder)
        late = LateEvidence(desk, scope, old)
        assert len(late.collect()) == 2
        assert late.route(e, registry) == tickets
        probe = VirtualProbe()
        probe.logs = {}
        notices = []
        worker = ReleaseInspector(e, probe, notices.append)
        sensors = {
            h: dict(host="PASSED", devices={"port_error/sim_rdma0:1": True})
            for h in host_keys
        }
        emit(Path("sensors.json"), sensors)
        checks = worker.poll()
        assert set(probe.logs) == {"v0001"} and len(checks) == 1 and not notices
        drain(desk)
        assert desk.case_status(key)["pending"]["device"] == [busy]
        stamp(
            "idle_checked",
            checks=checks,
            probe=probe.logs["v0001"],
            status=desk.case_status(key),
        )
        current_key = host_keys["v0002"]
        until(
            lambda: late.feedback(current_key, registry)["progress"] == "advanced", 12
        )
        assert read(root / "question.json")["host"] is None
        stamp(
            "current_job",
            status=late.feedback(current_key, registry),
            node=inv.state("v0002"),
            allocation=lookup(new[0])[1],
            answer=read(root / "answer.json"),
        )
        assert not worker.poll() and not notices
        final = joined(root, procs)
        (root / "finish").touch()
        assert manager.wait(5) == 0
        complete("holder")
        until(lambda: state(new[0])["JobState"] == "COMPLETED", 10)
        checks = worker.poll()
        drain(desk)
        assert not notices and len(checks) == 1 and desk.case_status(key)["closed"]
        stamp(
            "busy_checked",
            checks=checks,
            probe=probe.logs["v0002"],
            status=desk.case_status(key),
            workers=workers,
            proof=final,
        )
    finally:
        for p in [manager, *procs]:
            if p and p.poll() is None:
                p.kill()
                p.wait(5)
