"""The private site owns the workers, manager lifetime, and existing case log."""

from dataclasses import asdict
from functools import partial
from pathlib import Path
import os
import secrets
import signal
import subprocess as sp
import sys
import time
from types import SimpleNamespace as NS

from adapters.checkpoints import claim
from adapters.job_link import exclusive
from adapters.metastack.reconcile import reconcile_delivery
from adapters.metastack.shared import Shared
from adapters.metastack.watch import JobWatch
from base_work import e, emit, inv, jobs, read, stamp, until
from ccld_sop.capacity import Request
from ccld_sop.opportunity import Work
from pair import spawn, wait, joined
from station import IncidentDesk, RecoveryChannel, folder, sink, drain


def registration(name, hosts):
    job = jobs[name] = e.reserve("train-" + name, ",".join(hosts), len(hosts))
    scope = (job, secrets.token_hex(12), 0)

    def lookup(j):
        state, allocation = e.inspect(j)
        assert j == job and state["Restarts"] == "0" and state["JobState"] == "RUNNING"
        return scope, allocation

    root = Path.cwd() / name
    root.mkdir()
    init = dict(
        job=job,
        attempt=scope[1],
        epoch=0,
        hosts=hosts,
        updates=180,
        delay_ms=20,
        faults=1,
    )
    emit(root / "allocation.json", init)
    emit(
        root / "manifest.json",
        dict(
            job=job,
            attempt=scope[1],
            epoch=0,
            step_receipts=True,
            checkpoint=str(root / "checkpoints"),
        ),
    )
    emit(
        root / "domain.json", dict(world_size=2, groups=[dict(axis="DP", ranks=[0, 1])])
    )
    return root, scope, lookup


def site_client(job, lookup):
    client = NS(current_job_id=job, get_job_nodes=lambda **kw: (True, lookup(job)[1]))
    client.recovery_channel = lambda group: RecoveryChannel(client, group)
    return client


def inspect_free(node):
    def idle():
        inv.report("v0013", "PULSE")
        return inv.state(node).get("Comment") == "SOP2/SUSPECT/0"

    until(idle, 10)
    inspection = inv.check(node)
    assert inv.inspect(node)
    assert inspection.report("PASS") == "SOP2/READY/0"
    return inv.state(node)


def training(complete, delayed=None):
    root, scope, lookup = registration("a", ["v0001", "v0002"])
    job = scope[0]
    offline = False
    if delayed:
        emit(
            root / "allocation.json",
            dict(read(root / "allocation.json"), lost_reply=True),
        )

    def resolve(job):
        if offline:
            raise TimeoutError("isolated management outage")
        return lookup(job)

    client = site_client(job, resolve)
    procs = spawn(root)
    controller = None

    def start():
        with (root / "control.log").open("a") as log:
            return sp.Popen(
                [sys.executable, "-B", "-u", "/ft/tests/managed.py"],
                env=dict(os.environ, DEST=str(root)),
                stdout=log,
                stderr=sp.STDOUT,
            )

    def load():
        return JobWatch(IncidentDesk(folder), scope, root, resolve, age=1.8, stall=2.3)

    def check():
        if controller.poll() not in (None, -signal.SIGKILL):
            raise RuntimeError("manager exited")
        drain(watch.desk)
        watch.poll(partial(reconcile_delivery, client))
        watch.desk.deliver(sink)
        time.sleep(0.08)
        return watch.record

    def phase(label):
        stamp(label, record=watch.record, status=watch.desk.status(job))

    def progress(kind):
        until(
            lambda: check().get("owner") == "site" and watch.record["progress"] == kind,
            12,
        )
        phase(kind)

    def rejoin():
        nonlocal controller
        controller = start()
        until(
            lambda: check()["owner"] != "site"
            and read(root / "online.json")["boot"] == watch.record["owner"],
            15,
        )
        (key,) = watch.record["offer"]["pending"]["training"]
        status = watch.desk.case_status(key)
        assert not status["closed"] and status["pending"]["training"] == [key]
        stamp(
            "rejoined",
            link=read(root / "online.json"),
            record=watch.record,
            case=status,
        )

    try:
        workers = wait(root, procs, "ready")
        controller = start()
        until(
            lambda: (root / "online.json").exists() or controller.poll() is not None, 15
        )
        assert controller.poll() is None
        emit(root / "window.json", {})
        watch = load()
        if delayed:
            delayed.archive(watch).register(lookup)
            delayed.capture(root, workers, scope)

        def observed():
            check()
            return (root / "before-use.json").exists()

        until(observed, 30)
        stamp(
            "first",
            workers=workers,
            link=read(root / "online.json"),
            cases=watch.desk.cases,
            job=job,
            grant=read(root / "before-use.json"),
        )
        assert len(lookup(job)[1]) == 3
        controller.kill()
        controller.wait(3)
        if delayed:
            offline = True
            progress("unknown")
            assert (
                len(lookup(job)[1]) == 3
                and watch.record["offer"]["pending"]["transfer"]
            )
            assert not watch.record["offer"]["ready"]
            stamp("isolated", allocation=lookup(job)[1], record=watch.record)
            watch = load()
            assert check()["owner"] == "site"
            offline = False
        progress("advancing")
        until(
            lambda: check()["outcome"] == "returned" and watch.record["offer"]["ready"],
            8,
        )
        assert lookup(job)[1] == ["v0001", "v0002"]
        stamp(
            "live_return", job=job, record=watch.record, verified=inspect_free("v0013")
        )
        old = watch.record["incident"]
        watch = load()
        assert watch.record["incident"] == old
        (root / "pause").touch()
        progress("stalled")
        # This stops only one supervised CPU child including its independent reporter.
        procs[1].send_signal(signal.SIGSTOP)
        time.sleep(2.1)
        progress("unknown")
        procs[1].send_signal(signal.SIGCONT)
        (root / "pause").unlink()
        progress("advancing")
        rejoin()
        first = read(root / "job-link.json")
        controller.kill()
        controller.wait(3)
        progress("advancing")
        assert watch.record["incident"] != old
        assert first["accepted"] != watch.record["offer"]["token"]
        rejoin()
        final = joined(root, procs)
        until(lambda: read(root / "job-link.json")["common"] == final[0]["step"], 8)
        (root / "finish").touch()
        assert controller.wait(5) == 0
        drain(watch.desk)
        if delayed:
            (key,) = watch.desk.cases
            delayed.archive(watch).seal(lookup, key)
        watch.desk.confirm_end(scope, "completed", final)
        assert watch.poll() == "terminal"
        complete("a")
        stamp("final", workers=workers, proof=final, status=watch.desk.status(job))
    finally:
        for p in [controller, *procs]:
            if p and p.poll() is None:
                p.kill()
                p.wait(5)


def exercise(complete, state, delayed=None):
    os.environ.update(CCLD_SOP_Q2="plan", INTERVAL_MONITOR="1")
    emit(Path("window.json"), {})
    if inv.state("v0013").get("Comment") != "SOP2/READY/0":
        test = inv.check("v0013")
        assert inv.inspect("v0013")
        assert test.report("PASS") == "SOP2/READY/0"
    training(complete, delayed)
    if delayed:
        delayed.reuse(complete, state)
    for case, i in [("unused", 3), ("uncertain", 5), ("applied", 7)]:
        handoff(case, [f"v{i:04d}", f"v{i+1:04d}"], complete, state, delayed=delayed)
    stamp("finished_watch")


def handoff(name, hosts, complete, state, *, delayed=None):
    # Real controller operations, fixture inputs for the execution boundary.
    import json

    root, scope, lookup = registration(name, hosts)
    job, run, epoch = scope
    client = site_client(job, lookup)
    desk = IncidentDesk(folder)
    watch = JobWatch(desk, scope, root, lookup, age=1.8, stall=2.3)

    def record(event, **data):
        with (root / "capacity.jsonl").open("a") as out:
            print(json.dumps(dict(event=event, **data)), file=out)

    def check():
        drain(watch.desk)
        result = watch.poll(partial(reconcile_delivery, client))
        watch.desk.deliver(sink)
        return result

    def commit():
        record(
            "resumed",
            proof=dict(
                request=key,
                epoch=1,
                hosts=target,
                instances=["new-0", "new-1"],
                loaded=24,
                first=25,
                digests_checked=True,
            ),
        )

    port = Shared(client, hosts, run, epoch)
    key = secrets.token_hex(8)
    req = Request(job, run, epoch, key, 41, 0, 1, tuple(hosts))
    spare = "v0013"
    if inv.state(spare).get("Comment") != "SOP2/READY/0":
        test = inv.check(spare)
        assert inv.inspect(spare)
        assert test.report("PASS") == "SOP2/READY/0"
    with exclusive(root) as owner:
        assert owner
        port.move(req, hosts[1], Work(41, 1100, 17, 129000, 236000, 83000), 30000)
        record("move", request=asdict(req), source=hosts[1])
        until(lambda: port.status(req) == "OFFER", 10)
        receipt = port.readback()
        assert receipt["status"] == "DELIVERED" and receipt["new_host"] == spare
        target = [hosts[0], spare]
        if name != "unused":
            claim(
                root,
                key,
                dict(
                    request=key,
                    action="REPLACE",
                    job=job,
                    attempt=run,
                    epoch=0,
                    original=hosts,
                    target=target,
                    from_step=24,
                ),
            )
            record(
                "activate",
                plan=dict(
                    job=job,
                    attempt=run,
                    epoch=1,
                    request=key,
                    hosts=target,
                    checkpoint=24,
                ),
            )
        if name == "applied":
            if delayed:
                emit(
                    root / "hold.json",
                    dict(
                        action="HOLD",
                        job=job,
                        attempt=run,
                        epoch=epoch,
                        request=key,
                        reason="unconfirmed_completion",
                        first=dict(request=key, step=25),
                    ),
                )
            else:
                commit()
        emit(
            root / "job-link.json",
            dict(
                scope=scope,
                boot="lost",
                active=True,
                observed_ns=time.time_ns() - int(5e9),
                common=41,
                accepted=None,
            ),
        )
        assert check() == "site" and len(lookup(job)[1]) == 3
        stamp("still_owned", name=name, scope=scope, request=key, record=watch.record)
    # A station restart while the worker owner is gone must not create a second request.
    watch = JobWatch(IncidentDesk(folder), scope, root, lookup, age=1.8, stall=2.3)
    check()
    if name == "applied" and delayed:
        assert watch.record["outcome"] == "review" and len(lookup(job)[1]) == 3
        stamp(
            "await_proof", request=key, allocation=lookup(job)[1], record=watch.record
        )
        commit()
        watch = JobWatch(IncidentDesk(folder), scope, root, lookup, age=1.8, stall=2.3)
        check()
    stamp(
        "reconcile",
        name=name,
        scope=scope,
        request=key,
        allocation=lookup(job)[1],
        record=watch.record,
        status=watch.desk.status(job),
    )
    if name == "uncertain":
        assert (
            watch.record["outcome"] == "review" and not watch.record["offer"]["ready"]
        )
        assert len(lookup(job)[1]) == 3
        # Only the terminal allocation can settle this unknown launch.
    else:
        expected = target if name == "applied" else hosts
        assert lookup(job)[1] == expected
        returned = hosts[1] if name == "applied" else spare
        verified = inspect_free(returned)
        check()
        assert not watch.desk.status(job)["pending"]["transfer"]
        assert watch.record["offer"]["ready"] == (name == "unused")
        stamp(
            "inspected",
            name=name,
            job=job,
            returned=returned,
            verified=verified,
            record=watch.record,
            status=watch.desk.status(job),
        )
    complete(name)
    until(lambda: state(job)["JobState"] == "COMPLETED", 10)
    if name == "applied" and delayed:
        # After the new allocation ends its replacement is released too.
        # Wait for that final inspection before declaring the exercise done.
        stamp("successor_return", job=job, returned=spare, verified=inspect_free(spare))
    if name == "uncertain":
        stamp(
            "terminal_return",
            name=name,
            job=job,
            returned=spare,
            verified=inspect_free(spare),
        )

    def settled():
        drain(watch.desk)
        return not watch.desk.status(job)["pending"]["transfer"]

    until(settled, 10)
    watch.desk.confirm_end(
        scope, "completed", dict(job=job, state=state(job)["JobState"])
    )
    assert watch.poll() == "terminal" and watch.desk.status(job)["closed"]
    stamp(
        "closed", name=name, job=job, record=watch.record, status=watch.desk.status(job)
    )
