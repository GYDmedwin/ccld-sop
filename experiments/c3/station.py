"""Isolated site exercise. Only support uses controlled Job inputs."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import secrets
from threading import Event
from types import SimpleNamespace as NS

from base_work import e, emit, jobs, read, stamp, until, inv
from cases import joint, matrix, out
from adapters.metastack import MetaStack
from adapters.metastack.incidents import IncidentDesk, SiteInbox
from adapters.assistance import JobAssistance
from adapters.inspection import JobCheck
from adapters.impact import JobReports
from ccld_sop.policy import Action
from cluster_manager.node_management.recovery_channel import RecoveryChannel

folder = out / "station"
sink = SiteInbox(e, folder / "inbox")


def drain(desk):
    desk.poll("ctld.log")
    desk.deliver(sink)


def watch(stop):
    desk = IncidentDesk(folder)
    while not stop.wait(0.1):
        drain(desk)
        take_repairs(desk)


def take_repairs(desk):
    # C2 writes this list only after the simulated operator reads the inbox.
    if (out / "received.json").exists() and not (out / "accepted.json").exists():
        notices = read(out / "received.json")
        for notice in notices:
            match = next(
                (r for r in desk.devices.values() if r["ticket"] == notice["ticket"]),
                None,
            )
            if (
                match
                and not match.get("owner")
                and match["state"] in ("CHECKING", "QUARANTINED")
            ):
                desk.accept_device(notice, "device-owner")
        if sum(bool(v.get("owner")) for v in desk.devices.values()) == len(notices):
            emit(out / "accepted.json", desk.devices)


def support(complete, state):
    emit(Path("window.json"), {})
    host = "v0001"
    job = jobs["support"] = e.reserve("train-support", host, 1)
    client = NS(
        current_job_id=job, get_job_nodes=lambda **kw: (True, e.inspect(job)[1])
    )
    client.recovery_channel = lambda hosts: RecoveryChannel(client, hosts)
    run = secrets.token_hex(12)
    desk = IncidentDesk(folder)

    def bind(epoch):
        root = Path("manager-" + str(epoch))
        root.mkdir()
        inbox = NS(root=root, job=job, binding=dict(attempt=run, epoch=epoch))
        port = MetaStack(client, e.inspect(job)[1], run, epoch)
        return inbox, port

    def note(label):
        drain(desk)
        stamp(label, job=job, status=desk.status(job), notices=list(desk.deliveries))

    inbox, port = bind(0)
    facts = NS(common_update=24, interrupted=True, conflict=False)
    session = NS(hold=None, need=None)
    with closing(JobAssistance(inbox, job)) as helpdesk:
        helpdesk.connect(port)
        helpdesk.evaluate(
            NS(action=Action.WAIT, reason="unusable"),
            facts,
            dict(owner="operator", reason="no_recovery_point"),
            -1,
            session,
        )
    assert not helpdesk.pending
    desk.poll("ctld.log")

    def outage(key, notice):
        raise OSError("controlled inbox failure")

    desk.deliver(outage)
    stamp("outage", status=desk.status(job))
    desk = IncidentDesk(folder)
    note("blocked")
    key = next(iter(desk.cases))
    desk.claim(key, 1, "on-call")
    desk.operator(key, 1, "on-call", "checkpoint", "controlled missing checkpoint")
    note("claimed")
    with closing(JobAssistance(inbox, job)) as h:
        h.connect(port)
        h.evaluate(NS(action=Action.CONTINUE), facts, None, -1, session)
    assert not h.pending
    note("withdrawn")
    with closing(JobReports(inbox, job)) as reports:
        reports.connect(port)
        reports.execution("restart", secrets.token_hex(8), 16, first=17)
    assert not reports.pending
    note("replaying")
    # A lost handoff receipt despite observed training. No ownership is inferred.
    missing = secrets.token_hex(8)
    spare = "v0013"
    check = inv.check(spare)
    assert inv.inspect(spare)
    check.report("PASS")
    port.submit(
        NS(
            job_id=job,
            attempt=run,
            epoch=0,
            target=1,
            minimum=1,
            request_id=missing,
            retained=[host],
        ),
        30000,
    )
    until(lambda: (state(job)["Comment"] or "").startswith("OFFER:"), 10)
    delivery = port.readback()
    assert delivery["status"] == "DELIVERED" and delivery["new_host"] == spare
    stamp("delivery", receipt=delivery)
    # Simulated progress after a real expansion. Suppress only the ACK.
    with closing(JobReports(inbox, job)) as reports:
        reports.connect(port)
        reports.execution("replace", missing, 24, first=25)
    assert not reports.pending
    note("progress")

    with closing(JobAssistance(inbox, job)) as h:
        h.connect(port)
        h.handoff(
            dict(
                request=missing,
                first=dict(request=missing, step=25),
                reason="unconfirmed_completion",
            ),
            24,
        )
    assert not h.pending
    note("missing")
    inbox, port = bind(1)
    with closing(JobAssistance(inbox, job)) as h:
        h.connect(port)
        h.request("reconcile_allocation", 25)
    assert not h.pending
    desk = IncidentDesk(folder)
    note("changed")
    case = next(k for k, r in desk.cases.items() if r["epoch"] == 1)

    def lookup(jid):
        info, hosts = e.inspect(jid)
        assert info["JobState"] == "RUNNING" and jid == job
        return port.scope, hosts

    def query():
        desk.check_progress(case, inbox.root, host, lookup)

    query()
    check = JobCheck(inbox.root)
    s = NS(
        job_id=job,
        planner=NS(view=NS(attempt=run, epoch=1)),
        port=port,
        hold=None,
        activated=False,
        need=None,
    )
    for step in (25, 26):
        check.observe(
            s,
            NS(
                common_update=step,
                conflict=False,
                interrupted=False,
                hosts=[host],
                awaiting_progress=False,
            ),
            NS(action=Action.CONTINUE),
            None,
        )
        query()
    assert desk.cases[case]["progress"] == "advanced"
    note("checked")
    desk.claim(case, 1, "on-call")
    desk.operator(case, 1, "on-call", "resolved", lookup(job)[1])
    old = next(k for k, r in desk.cases.items() if r.get("request") == missing)
    revision = desk.cases[old]["revision"]
    desk.claim(old, revision, "resource-owner")
    try:
        desk.operator(
            old, revision, "resource-owner", "resolved", "training has advanced"
        )
    except ValueError:
        note("early_denied")
    else:
        raise AssertionError("completion without native handoff proof")
    complete("support")
    until(lambda: state(job)["JobState"] == "COMPLETED", 10)
    # Controlled final input for this support exercise, not a training run.
    desk.confirm_end(port.scope, "completed", dict(controlled=True, native=state(job)))
    desk = IncidentDesk(folder)
    note("exited")

    def returned():
        inv.report(host, "PULSE")
        drain(desk)
        return desk.transfers[job + "/" + missing].get("returned")

    until(returned, 10)
    assert inv.inspect(spare)
    assert inv.check(spare).report("PASS") == "SOP2/READY/0"
    note("returned")
    desk.operator(
        old,
        revision,
        "resource-owner",
        "resolved",
        dict(request=missing, returned=spare),
    )
    note("settled")


def exercise(scene, run, complete, state, nodes):
    if scene == "support":
        support(complete, state)
    else:
        stop = Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            worker = pool.submit(watch, stop)
            try:
                if scene == "matrix":
                    matrix(complete)
                else:
                    joint(run, complete, state, nodes, repair=True)
            finally:
                stop.set()
                worker.result()
    desk = IncidentDesk(folder)
    drain(desk)
    desk.check_devices(inv.state)
    if scene == "joint":
        for path in (Path("a/next/next"), Path("e/next")):
            final = read(path / "allocation.json")
            both = [read(path / f"done-{r}.json") for r in (0, 1)]
            assert {r["step"] for r in both} == {final["updates"]} and both[0][
                "state"
            ] == both[1]["state"]
            assert state(final["job"])["JobState"] == "COMPLETED"
            desk.confirm_end(
                (final["job"], final["attempt"], final["epoch"]), "completed", both
            )
    emit(out / "c3.json", {k: dict(job=j, **desk.status(j)) for k, j in jobs.items()})
