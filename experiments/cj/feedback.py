"""Controlled checkpoint changes and questions, then a live CPU training fault."""

from contextlib import closing
import json
import os
from pathlib import Path
import secrets
import time
from types import SimpleNamespace as NS

from base_work import alert, children, e, emit, inject, inv, jobs, read, stamp, until
from station import (
    IncidentDesk,
    JobAssistance,
    JobCheck,
    MetaStack,
    RecoveryChannel,
    folder,
    sink,
)
from trial import launch
from ccld_sop.policy import Action


def registered(scope):
    def lookup(job):
        assert job == scope[0]
        info, members = e.inspect(job)
        assert info["JobState"] == "RUNNING" and info["Restarts"] == "0"
        return scope, members

    return lookup


def flush(service):
    service.poll()
    if service.future:
        service.future.result(5)
    assert not service.pending


def questions(complete):
    name, host = "query", "v0001"
    job = jobs[name] = e.reserve("train-" + name, host, 1)
    scope = (job, secrets.token_hex(12), 0)
    client = NS(
        current_job_id=job, get_job_nodes=lambda **kw: (True, e.inspect(job)[1])
    )
    client.recovery_channel = lambda hosts: RecoveryChannel(client, hosts)
    port = MetaStack(client, [host], *scope[1:])
    root = Path(name)
    root.mkdir()
    inbox = NS(root=root, job=job, binding=dict(attempt=scope[1], epoch=0))
    check = JobCheck(root)
    lookup = registered(scope)
    session = NS(
        job_id=job,
        port=port,
        planner=NS(view=NS(**inbox.binding)),
        need=None,
        hold=None,
        activated=False,
    )

    def step(i):
        check.observe(
            session,
            NS(
                common_update=i,
                conflict=False,
                interrupted=False,
                hosts=[host],
                awaiting_progress=False,
            ),
            NS(action=Action.CONTINUE),
            None,
        )

    desk = IncidentDesk(folder)
    with closing(JobAssistance(inbox, job)) as helpdesk:
        helpdesk.connect(port)
        for i in range(3):
            before = 10 * (i + 1)
            helpdesk.request("reconcile_allocation", before)
            flush(helpdesk)
            desk.poll("ctld.log")
            (key,) = desk.status(job)["pending"]["help"]
            desk.check_progress(key, root, host, lookup)
            question = read(root / "question.json")
            assert question["case"] == helpdesk.last.ticket
            desk = IncidentDesk(folder)
            if i:
                earlier = read(root / "answer.json")
                assert earlier["question"] != question
                desk.check_progress(key, root, host, lookup)
                assert desk.cases[key]["progress"] == "unconfirmed"
            step(before)
            if i == 2:
                # Simulate an earlier reply arriving after the new question.
                emit(root / "answer.json", first_answer)
                desk.check_progress(key, root, host, lookup)
                assert desk.cases[key]["progress"] == "unconfirmed"
            if i != 1:
                step(before + 1)
                desk.check_progress(key, root, host, lookup)
                assert desk.cases[key]["common"] == before + 1
                assert read(root / "question.json")["host"] is None
            answer = read(root / "answer.json")
            if not i:
                first_answer = answer
            progress = desk.cases[key]["progress"]
            helpdesk.withdraw(answer["common"])
            flush(helpdesk)
            desk.poll("ctld.log")
            assert read(root / "question.json")["host"] is None
            stamp(
                "question",
                question=question,
                progress=progress,
                answer=answer,
                late_ignored=i == 2,
                retired=True,
            )
    complete(name)


def checkpoints(complete, state):
    """Use real CM inputs with synthetic steps, no simulated training success."""
    root = Path.cwd() / "a"
    root.mkdir()
    os.environ.update(DEST=str(root), CCLD_SOP_Q2="plan", INTERVAL_MONITOR="1")
    import cm_live as cm

    cm.root = root
    hosts = ["v0002", "v0003"]
    job = jobs["a"] = e.reserve("train-a", ",".join(hosts), 2)
    scope = (job, secrets.token_hex(12), 0)
    b = dict(attempt=scope[1], epoch=0)
    init = dict(job=job, **b, hosts=hosts)
    ckpt = root / "ckpt"
    for sub in ("events", "steps", "watch"):
        (root / sub).mkdir()
    emit(
        root / "manifest.json",
        dict(job=job, **b, step_receipts=True, checkpoint=str(ckpt)),
    )
    emit(
        root / "domain.json", dict(world_size=2, groups=[dict(axis="DP", ranks=[0, 1])])
    )
    m = cm.DistributedJobManager(
        dict(
            job_name="train-a",
            job_id=job,
            hostfile=str(root / "hosts"),
            cluster_schedule="SLURM",
        ),
        str(root),
    )
    port = MetaStack(m.slurm_mgr, hosts, *scope[1:])
    cm.bind_manager(m, init)
    p = m.ctx.sop_planner

    def tick():
        p.inbox.next_poll = 0
        m._execute(m._next_command())
        flush(p.assistance)
        return p.previous

    def save(i):
        data = ckpt / f"iter_{i:07d}" / "rank.pt"
        data.parent.mkdir(parents=True)
        data.write_bytes(b"fixture")
        m.event_bus.publish(
            cm.Event(
                cm.EventType.LOG_MONITOR,
                dict(**b, type="checkpoint_saved", iteration=i, path=str(ckpt)),
            )
        )
        return data

    def write(rank, kind, **values):
        name = f"p{rank}"
        directory = "steps" if kind == "step_end" else "events"
        row = dict(
            **b,
            instance=name,
            rank=rank,
            pid=100 + rank,
            host=hosts[rank],
            kind=kind,
            **values,
        )
        with (root / directory / (name + ".jsonl")).open("a") as f:
            print(json.dumps(row), file=f)

    for r in range(2):
        write(r, "process_start", device="0")
        for i in range(1, 4):
            write(r, "step_end", iteration=i, consumed_samples=i * 4, skipped=False)
    file = save(1)
    tick()
    with closing(cm.Coordination(p, port, job, budget_ms=20000)) as session:

        def unused(*args):
            raise AssertionError("no worker may launch during review")

        session.bind_checkpoint(unused, unused)
        write(1, "process_exit", code=3)
        e.run(
            "scontrol",
            "update",
            "NodeName=" + hosts[1],
            "State=DOWN",
            "Reason=InjectedVirtualOutage",
        )
        until(lambda: e.inspect(job)[1] == hosts[:1], 7)
        tick()
        desk = IncidentDesk(folder)
        for i in (1, 2, 3):
            old = session.need
            assert old.update == i and state(job)["Comment"].startswith("QUEUED:")
            file.rename(file.with_suffix(".offline"))
            tick()
            assert session.hold["status"] == "WITHDRAWN"
            if i == 1:
                file = save(2)
            tick()
            assert session.hold and session.need == old
            lookup = registered(scope)
            if i == 2:
                desk.poll("ctld.log")
                (key,) = desk.status(job)["pending"]["help"]
                rev = desk.cases[key]["revision"]
                desk.claim(key, rev, "on-call")
                desk = IncidentDesk(folder)
                desk.poll("ctld.log", jobs={scope: (root, lookup)})
                assert read(root / "recheck.json")["request"] != old.request_id
                assert desk.review_job(
                    key,
                    rev,
                    root,
                    lookup,
                    actor="on-call",
                    proof="checked native cancellation",
                )
                # New evidence becomes available after the site issued its conclusion.
                file = save(3)
            else:
                desk.poll("ctld.log", jobs={scope: (root, lookup)})
            fact = read(root / "recheck.json")
            assert fact["request"] == old.request_id
            result = tick()
            assert not session.hold and not session.activated
            if i < 3:
                assert (
                    session.need.update == i + 1
                    and session.need.request_id != old.request_id
                )
            else:
                assert not session.need and result["action"] == "WAIT"
            stamp(
                "checkpoint_change",
                reviewer="on-call" if i == 2 else "automatic",
                old=old.request_id,
                fact=fact,
                result=result,
                next_step=session.need.update if session.need else None,
            )
            desk.poll("ctld.log")
        assert not desk.status(job)["pending"]["transfer"]
        assert (
            sum(
                n["job"] == job and n["kind"] == "blocked"
                for n in desk.deliveries.values()
            )
            == 1
        )
    complete("a")
    desk.poll("ctld.log")
    # The checkpoint-only fixture ends here, without a fabricated first commit.
    assert desk.status(job)["pending"]["training"]


def assisted(complete, state, nodes):
    """Use live CPU workers, a genuine refusal, and one simulated site operator."""
    root = launch("h", ["v0008", "v0009", "v0010"])
    job = jobs["h"]
    init = read(root / "allocation.json")
    scope = (job, init["attempt"], 0)
    lookup = registered(scope)
    desk = IncidentDesk(folder)
    until(lambda: (root / "startup.json").exists())
    begin = time.monotonic_ns()
    emit(root / "window.json", dict(start_ns=begin, end_ns=begin + 21_000_000_000))
    time.sleep(3)
    emit(root / "interrupt", 1)
    until(lambda: alert(root), 16)
    inject(root)

    def held():
        e.run("scontrol", "update", "NodeName=v0013", "Comment=SOP2:PULSE")
        desk.poll("ctld.log", jobs={scope: (root, lookup)})
        return desk.status(job)["pending"]["help"]

    until(held, 18)
    (key,) = held()
    row = desk.cases[key]
    rev = row["revision"]
    assert (
        row["reason"].startswith("capacity_") and not (root / "recheck.json").exists()
    )
    desk.claim(key, rev, "on-call")
    desk.deliver(sink)
    check = inv.check("v0013")
    assert inv.inspect(check.name)
    check.report("PASS")
    time.sleep(0.6)
    assert (root / "hold.json").exists() and not (root / "plan.json").exists()
    assert not desk.review_job(key, rev, root, lookup, actor="other", proof="stale")
    stamp(
        "waiting_for_operator",
        request=row["request"],
        node=check.name,
        receipt=state(job),
        state=inv.state(check.name)["Comment"],
    )
    assert desk.review_job(
        key, rev, root, lookup, actor="on-call", proof="review with spare ready"
    )
    stamp(
        "assisted",
        old=row["request"],
        fact=read(root / "recheck.json"),
        pending=desk.status(job)["pending"],
    )
    until(lambda: (root / "committed.json").exists(), 45)
    until(lambda: all(children["h" + name].poll() == 0 for name in ("cm", "agent")), 65)
    desk.poll("ctld.log")
    desk.deliver(sink)
    assert desk.status(job)["closed"], desk.status(job)
    complete("h")
    until(lambda: all(state(j)["JobState"] == "COMPLETED" for j in jobs.values()))

    def released():
        e.run("scontrol", "update", "NodeName=v0013", "Comment=SOP2:PULSE")
        return inv.state(check.name).get("Comment") == "SOP2/SUSPECT/0"

    until(released, 12)
    review = inv.check(check.name)
    assert inv.inspect(check.name)
    review.report("PASS")
    assert inv.state(check.name)["Comment"].startswith("SOP2/READY/0")
    assert all(r["GresUsed"].split("(")[0] == "gpu:0" for r in nodes().values())
    stamp(
        "restored",
        returned=check.name,
        first=read(root / "first_commit.json"),
        final=read(root / "committed.json"),
        job=job,
        status=desk.status(job),
    )


def exercise_feedback(complete, state, nodes):
    Path("feedback").touch()
    emit(Path("window.json"), {})
    questions(complete)
    checkpoints(complete, state)
    assisted(complete, state, nodes)
