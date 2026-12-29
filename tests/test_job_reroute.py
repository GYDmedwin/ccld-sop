"""The same execution can accept or decline a drained-path offer."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from adapters.reroute import listen, ask
from adapters.route_worker import validate
from tests.test_cm import task, tick, write, update
from tools.replay_cm import lines, read


@pytest.fixture
def ready(task):
    update(task, 1)
    tick(task)
    planner = task.ctx.sop_planner
    offer = dict(
        job="train",
        **planner.inbox.binding,
        after=1,
        ranks=[["p0", 1, 1, 0, True], ["p1", 1, 0, 2, True]]
    )
    return planner, offer


def test_same_job_command_before_any_switch(ready):
    p, report = ready
    assert p.previous["action"] == "CONTINUE"
    assert not validate(p.previous, report)
    reply = p.reroute(report)
    assert reply["action"] == "REROUTE"
    assert validate(reply, report) == {0, 1}
    assert not validate(reply, dict(report, epoch=4))
    assert not validate(dict(reply, pairs=[[0, 1]]), report)
    assert p.reroute(report)["reason"] == "already_handled"
    assert p.reports.last is None
    assert not (p.root / "job-impact.jsonl").exists()
    assert len(lines(p.root / "reroute.jsonl")) == 1


@pytest.mark.parametrize(
    "invalid",
    [
        "epoch",
        "job",
        "instance",
        "wrong_peer",
        "busy",
        "lost",
        "down",
        "mismatch",
        "no_error",
        "missing",
        "late",
        "pair",
        "unknown",
        "stopping",
        "control",
        "blocked",
        "progress",
        "retired",
    ],
)
def test_no_implicit_permission(ready, invalid):
    p, report = ready
    rows = report["ranks"]
    if invalid == "epoch":
        report["epoch"] = False
    if invalid == "job":
        report["job"] = "other"
    if invalid == "instance":
        rows[0][0] = "new"
    if invalid == "wrong_peer":
        rows[1][2] = 1
    if invalid == "busy":
        p.capacity = SimpleNamespace(activated=True)
    if invalid == "lost":
        write(p.manager, 1, "process_exit", code=7)
        tick(p.manager)
    if invalid == "down":
        p.down.add("b")
    if invalid == "mismatch":
        rows[0][1] = 2
    if invalid == "no_error":
        rows[1][3] = 0
    if invalid == "missing":
        rows[0][4] = None
    if invalid == "late":
        update(p.manager, 2)
        tick(p.manager)
    if invalid == "pair":
        rows[0][3] = 2
    if invalid == "unknown":
        rows[0][3] = -1
    if invalid == "stopping":
        p.previous["action"] = "REPLACE"
    if invalid == "control":
        (p.root / "hold.json").write_text("{}")
    if invalid == "blocked":
        p.blocked = True
    if invalid == "progress":
        p.view.steps.issue = "lost coverage"
    if invalid == "retired":
        p.inbox.closed = True
    reply = p.reroute(report)
    assert reply["action"] == "WAIT" and not reply["pairs"]
    assert not validate(reply, report)
    assert p.reports.last is None


def test_roundtrip_and_missing_job(ready, monkeypatch):
    p, report = ready
    with TemporaryDirectory(dir="/tmp") as td:
        root = Path(td)
        monkeypatch.setattr(p, "root", root)
        assert not validate(ask(root, report), report)
        with listen(p) as wait, ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(ask, root, report)
            wait(2)
            reply = future.result(timeout=3)
            assert validate(reply, report) == {0, 1}
            assert read(root / "reroute.jsonl")["action"] == "REROUTE"


def test_late_foreign_request_cannot_consume_local_action(ready):
    p, offer = ready
    assert p.reroute(dict(offer, epoch=2))["action"] == "WAIT"
    assert not (p.root / "reroute.jsonl").exists()
    assert validate(p.reroute(offer), offer) == {0, 1}


def test_restored_observer_waits_for_delivery_and_rejects_other_attempt(ready):
    from experiments.one_side.boundary import BoundaryHealth

    p, report = ready
    reply = p.reroute(report)
    observer = BoundaryHealth.from_command(p)
    assert observer.expected == ({(1, 0)}, 1, reply["request"])
    assert observer.repairs(p.view, [(0, 1)]) is None
    p.inbox.binding["attempt"] = "other"
    with pytest.raises(ValueError, match="unbound"):
        BoundaryHealth.from_command(p)


def test_incomplete_confirmation_cannot_prove_a_different_reroute(tmp_path):
    from experiments.one_side.boundary import BoundaryHealth
    from tools.replay_benefit import ingest, r, start

    source = r.OUTPUT / "CCLD-StreamHybrid/runs/confirm/result/node-0/auto1"
    if not (source / "manifest.json").is_file():
        pytest.skip("requires the mixed-parallel replay archive")
    job = start(source, tmp_path)
    p = job.ctx.sop_planner
    observer = p.inbox._transport_health = BoundaryHealth()
    ingest(job, source, -1, 40)
    tick(job)
    offer = dict(
        job=p.inbox.job,
        **p.inbox.binding,
        after=40,
        ranks=[
            [p.view.instances[r]["instance"], 40, r ^ 8, 2 if r in (8, 12) else 0, True]
            for r in range(16)
        ]
    )
    reply = p.reroute(offer)
    assert reply["action"] == "REROUTE"
    ingest(job, source, 40, 42)
    tick(job)
    assert p.last_health["reroute_request"] == reply["request"]
    assert p.reports.last.operation == reply["request"][:16]
    assert p.reports.last.result == "resumed"
    observer.expect_reroute([[8, 0]], 40, reply["request"])
    assert observer.assess(p.view)["transport"] == "unconfirmed"
    observer.expect_reroute(reply["pairs"], 39, reply["request"])
    assert observer.assess(p.view)["transport"] == "unconfirmed"
