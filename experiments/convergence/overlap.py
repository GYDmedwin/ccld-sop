"""An ordinary arrival followed by an unexpected one-node minimum."""

import json
import logging
import secrets
from tempfile import TemporaryDirectory
import subprocess
import sys
from pathlib import Path
import time

from adapters.metastack.standby import Standby
from base_work import e, emit, inv, jobs, stamp, until
from ccld_sop.capacity import Request
from supervisor import inspect_free, registration, site_client


def communication(complete, state):
    from experiments.convergence.replay import exercise
    from station import IncidentDesk, drain, folder

    logging.disable(logging.INFO)
    desk = IncidentDesk(folder)
    for key, hosts in (
        ("flight", ["v0007", "v0008"]),
        ("boundary", ["v0009", "v0010"]),
    ):
        source = Path("/ft") / key
        _, (job, _, epoch), lookup = registration(key, hosts)
        attempt = json.loads((source / "manifest.json").read_text())["attempt"]
        port = Standby(site_client(job, lookup), hosts, attempt, epoch)
        with TemporaryDirectory(dir="/tmp") as root:
            receipt = exercise(Path(root), key, source, port)
        drain(desk)
        # A desk restart must not republish a successfully routed impact.
        desk = IncidentDesk(folder)
        drain(desk)
        notices = [row for row in desk.deliveries.values() if row["job"] == job]
        assert len(notices) == 2 and all(
            n["route"] in ("inbox", "slurm") for n in notices
        )
        stamp("communication", job=job, mode=key, receipt=receipt, notices=notices)
        complete(key)
        until(lambda: state(job)["JobState"] == "COMPLETED", 10)
        desk.confirm_end(port.scope, "completed", state(job))
        assert desk.status(job)["closed"]


def exercise_pool(stack, normal, complete, state, snapshot):
    e.isolate()
    communication(complete, state)
    retained = ["v0004", "v0005"]
    _, (job, attempt, epoch), lookup = registration("risk", retained)
    port = Standby(site_client(job, lookup), retained, attempt, epoch)
    registration_info = port.register(retained, 1, False)
    stamp("risk", registration=registration_info, job=job)
    for name in ("v0003", "v0006"):
        check = inv.check(name)
        assert inv.inspect(name) and check.report("PASS") == "SOP2/READY/0"
    from experiments.convergence.replay import quote_calls

    for case in json.loads(Path("/ft/windows.json").read_text()):
        with TemporaryDirectory() as root:
            stats = quote_calls(Path(root), case, retained, port)
        stamp("quotes", name=case["name"], stats=stats)
    snapshot("before")
    normal(stack, dict(ordinary_us=80000, boot_ms=2000), "b", 26)

    def running():
        inv.report("v0013", "PULSE")
        return state(jobs["b"])["JobState"] == "RUNNING"

    until(running, 12)
    ordinary = state(jobs["b"])["NodeList"]
    snapshot("borrowed")
    emit(Path("window.json"), dict(end_ns=time.monotonic_ns() + 30_000_000_000))
    worker = stack.enter_context(
        subprocess.Popen(
            [sys.executable, "-B", "/ft/runtime/ordinary.py", str(Path.cwd() / "b")]
        )
    )
    req = Request(job, attempt, epoch, secrets.token_hex(8), 41, 1, 1, tuple(retained))
    port.submit(req, 30000)
    first = state(job)["Comment"].split(":")[0]
    grant = port.readback()
    stamp("demand", first=first, grant=grant, ordinary=ordinary, request=req.request_id)
    snapshot("during")
    assert worker.wait(timeout=40) == 0
    complete("b")
    until(lambda: state(jobs["b"])["JobState"] == "COMPLETED", 10)
    if not grant:
        # Release and inspect even if the earlier minimum has no eligible spare.
        def released():
            inv.report("v0013", "PULSE")
            return inv.state(ordinary).get("Comment") == "SOP2/SUSPECT/0"

        until(released, 10)
        check = inv.check(ordinary)
        assert inv.inspect(ordinary)
        check.report("PASS")
        grant = port.readback()
    else:
        inspect_free(ordinary)
    assert grant and grant["status"] == "DELIVERED"
    assert sorted(grant["allocation"]) == sorted(retained + [grant["new_host"]])
    stamp("receipt", grant=grant)
    # The simulated need ends before activation. Verify real membership on return.
    port.withdraw_need(req, grant)
    inspect_free(grant["new_host"])
    complete("risk")
    until(lambda: state(job)["JobState"] == "COMPLETED", 10)
    snapshot("after")
