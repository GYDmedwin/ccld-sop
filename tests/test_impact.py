"""Job decisions and the native controller extension, with no live Slurm or user."""

from contextlib import closing
from dataclasses import replace
import subprocess
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tools.replay_benefit import ingest, r, start
from tests.test_cm import task, update, write, feed, checkpoint
from tests.test_operations import prepared, deliver, native
from adapters.coordination import Coordination
from adapters.impact import JobReports
from adapters.metastack import MetaStack
from ccld_sop.policy import Evidence


class Controller:
    """Run the real SOP handlers with the existing isolated Slurm fixture."""

    def __init__(self, child):
        self.child = child
        self.receipts = []
        self.lock = Lock()

    def send(self, message):
        with self.lock:
            return self._exchange(message)

    def _exchange(self, message):
        self.child.stdin.write(message + "\n")
        self.child.stdin.flush()
        rc, count, owner, queue, mail, row, notice = (
            self.child.stdout.readline().rstrip("\n").split("|")
        )
        receipt = SimpleNamespace(
            rc=int(rc),
            count=int(count),
            owner=int(owner),
            queue=int(queue),
            mail=mail,
            row=row,
            notice=notice,
        )
        self.receipts.append(receipt)
        return receipt

    def run(self, *args):
        assert args[:-1] == ("scontrol", "update", "JobId=1")
        assert args[-1].startswith(("Comment=SOP3:IMPACT:", "Comment=SOP3:HELP:"))
        if self.send(args[-1].removeprefix("Comment=")).rc:
            raise ValueError("rejected")

    def bind(self, planner):
        site = Mock(current_job_id="1")
        site.recovery_channel.return_value = SimpleNamespace(s=self, job="1", sent=None)
        return MetaStack(site, ["v0001", "v0002"], **planner.inbox.binding)


@pytest.fixture
def controller(native):
    with subprocess.Popen(
        [native, "impacts"], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as child:
        try:
            yield Controller(child)
        finally:
            child.stdin.close()
        assert child.wait(timeout=5) == 0


def test_no_action_no_message_even_for_restart_plan(task, controller):
    p = task.ctx.sop_planner
    with closing(Coordination(p, controller.bind(p), "1", budget_ms=500)):
        update(task, 1)
        r.tick(task)
        feed(task, r.EventType.LOG_MONITOR, type="hang", cur_iter=1)
        assert r.tick(task)[0]["action"] == "WAIT"
        update(task, 2)
        assert r.tick(task)[0]["action"] == "CONTINUE"
        checkpoint(task, 2)
        write(task, 1, "process_exit", code=-9)
        assert r.tick(task)[0]["action"] == "RESTART_SAME"
    assert not p.reports.path.exists() and not controller.receipts


@pytest.mark.parametrize(
    "name, grade", [("balance0b", "stable"), ("single0b", "degraded")]
)
def test_archive_reroute_is_one_operation_without_approval(
    tmp_path, name, grade, controller
):
    source = r.OUTPUT / "CCLD-RDMA-Balance/evidence/last/result/node-0" / name
    job = start(source, tmp_path)
    p = job.ctx.sop_planner
    port = controller.bind(p)
    with closing(Coordination(p, port, "1", budget_ms=500)) as session:
        assert session.bound_reports
        after = -1
        for step in (40, 41, 42, 89):
            ingest(job, source, after, step)
            after = step
            r.tick(job)
            r.tick(job)
            if step == 40:
                assert not p.reports.path.exists()
        assert not session.need and not port.channel.sent and not port.submitted
    rows = r.lines(p.reports.path)
    assert [e["revision"] for e in rows] == [1, 2, 3]
    assert len({e["operation"] for e in rows}) == 1
    assert all(
        e["basis"] == 41 and e["rail"] == 0 and e["action"] == "reroute" for e in rows
    )
    assert [(e["result"], e["common"], e["performance"]) for e in rows] == [
        ("applied", 41, "pending"),
        ("resumed", 42, "pending"),
        ("resumed", 89, grade),
    ]
    a, b, c = controller.receipts
    assert a.count == 0 and b.count == b.owner == 1
    assert "progress is being checked" in a.row and b.row.endswith(b.notice)
    assert "step 89" in c.row and "step 89" not in b.row
    assert "alternate network path" in b.notice and "step 42" in b.notice
    assert c.count == (2 if grade == "degraded" else 1)
    assert ("Throughput fell" in c.notice) == (grade == "degraded")
    assert all(x.rc == x.queue == 0 and x.mail == "-" for x in (a, b, c))
    assert not p.reports.pending and r.read(p.reports.cursor) == 3
    assert JobReports(p.inbox).last == p.reports.last


@pytest.mark.parametrize(
    "case, local", [(None, True), (None, False), ("token", True), ("unbound", True)]
)
def test_restart_requires_execution(tmp_path, controller, case, local):
    manager, session = prepared(tmp_path, case, local=local)
    p = session.planner
    assert not p.reports.path.exists()
    with closing(session), closing(p.reports):
        p.reports.connect(controller.bind(p))
        session.enable_execution(read_dp=Mock() if case == "unbound" else None)
        if case == "token":
            with pytest.raises(ValueError, match="unverified"):
                r.tick(manager)
        elif local:
            r.tick(manager)
        else:
            deliver(manager, session)
        r.tick(manager)
    if case == "unbound":
        assert not controller.receipts and not p.reports.path.exists()
        return
    (receipt,) = controller.receipts
    assert receipt.rc == 0 and receipt.owner == receipt.count == 1
    row = p.reports.last
    assert row.action == ("restart" if local else "replace")
    if case == "token":
        assert row.result == "unconfirmed" and row.common is None
        assert (
            "Operator review" in receipt.notice and "confirmed at" not in receipt.notice
        )
    else:
        assert (row.result, row.basis, row.common) == ("resumed", 1, 2)
        assert "step 2" in receipt.notice
    if local:
        session.port.submit.assert_not_called()


def test_lost_reply_and_pending_grant_are_independent(task, controller):
    p = task.ctx.sop_planner
    port = controller.bind(p)
    assert controller.send("SOP3:NEED:aaaaaaaaaaaaaaaa:30000:v[0001-0002]").queue == 1
    started, resume = Event(), Event()

    def lost(row):
        port.report_impact(row)
        started.set()
        resume.wait(5)
        raise TimeoutError("lost controller response")

    with closing(p.reports):
        p.reports.connect(SimpleNamespace(scope=port.scope, report_impact=lost))
        p.reports.execution("restart", "b" * 16, 1, first=2)
        try:
            assert started.wait(3) and not p.reports.future.done()
            receipt = controller.receipts[-1]
            assert receipt.mail.startswith("QUEUED:") and receipt.count == 1
            assert controller.send("offer").mail.startswith("OFFER:")
        finally:
            resume.set()
    assert p.reports.pending and not p.reports.cursor.exists()
    with closing(JobReports(p.inbox)) as retry:
        retry.connect(port)
    last = controller.receipts[-1]
    assert last.queue == last.count == 1 and last.mail == "OFFER:aaaaaaaaaaaaaaaa:v0003"
    assert last.rc == 0 and not retry.pending and last.row == receipt.row
    assert not JobReports(p.inbox).pending


def test_stale_or_invalid_record_cannot_change_job_or_notify(controller):
    row = "SOP3:IMPACT:a/2/2/123/abcdef0123456789/reroute/resumed/41/42/pending/-/2/-"
    assert controller.send(row).count == 1
    for bad in ("a/1/3", "a/2/1", "b/2/3"):
        assert controller.send(row.replace("a/2/2", bad)).rc
    for bad in ("no_action", "alarm", "request"):
        assert controller.send(row.replace("reroute", bad)).rc
    assert controller.send(row.replace("/42/", "/41/")).rc
    assert controller.send(row.replace("/42/", "/43/")).rc
    assert all(
        e.row == row + " " + e.notice and e.count == 1 for e in controller.receipts
    )
    controller.send("foreign")
    assert controller.send(row).rc and controller.receipts[-1].row == "reserved"
    controller.send("requeue")
    assert controller.send(row).rc and controller.receipts[-1].count == 1


def test_incomplete_switch_and_later_observation_gap(task, controller):
    p = task.ctx.sop_planner
    pending = Evidence(("a", "b"), 41, awaiting_progress=True)
    switch = dict(transport="frame_repaired", repair={"path": "backup"}, repair_step=41)
    gap = dict(owner="operator", reason="observation_gap")
    with closing(p.reports):
        p.reports.connect(controller.bind(p))
        p.reports.transport({"transport": "unconfirmed"}, pending, None, gap)
        assert not p.reports.last
        p.reports.transport(switch, pending, None, None)
        assert p.reports.last.result == "applied"
        p.reports.transport({"transport": "unconfirmed"}, pending, None, gap)
        assert p.reports.last.result == "unconfirmed"
        # A pre-switch sample cannot characterize post-switch performance.
        review = dict(
            source="training_log",
            state="degraded",
            first=36,
            last=60,
            losses=[0.2, 0.2],
        )
        running = Evidence(("a", "b"), 60)
        p.reports.transport(switch, running, review, None)
        assert (
            p.reports.last.result == "resumed"
            and p.reports.last.performance == "pending"
        )
        p.reports.transport(switch, running, dict(review, first=42), None)
        assert p.reports.last.loss_bp == 2000
        p.reports.transport(
            switch,
            replace(running, common_update=80),
            dict(review, first=62, last=80, state="stable", losses=[0.0, 0.0]),
            None,
        )
        # A later slowdown or exit alone cannot reopen a closed operation.
        p.reports.transport(
            switch,
            replace(running, common_update=100),
            dict(review, first=82, last=100),
            None,
        )
        p.reports.transport({}, replace(running, interrupted=True), None, gap)
    assert [x.count for x in controller.receipts] == [0, 1, 2, 3, 4]
    assert "unconfirmed" in controller.receipts[1].notice
    assert "within the normal range" in controller.receipts[-1].notice


def test_delayed_batch_preserves_separate_switches(task):
    reports = task.ctx.sop_planner.reports
    health = dict(
        transport="frames_repaired",
        repairs=[
            dict(step=48, primary=1),
            dict(step=41, primary=0),
            dict(step=41, primary=0),
        ],
    )
    for _ in range(2):
        reports.transport(health, Evidence(("a", "b"), 50), None, None)
    rows = r.lines(reports.path)
    assert [(x["basis"], x["rail"]) for x in rows] == [(41, 0), (48, 1)]
    assert len({x["operation"] for x in rows}) == 2


def test_report_only_port_rejects_another_job_or_membership(task, controller):
    p = task.ctx.sop_planner
    port = controller.bind(p)
    assert p.capacity is None
    with pytest.raises(ValueError, match="foreign"):
        JobReports(p.inbox, job_id="2").connect(port)
    with closing(p.reports):
        p.reports.connect(port)
        p.reports.execution("restart", "a" * 16, 4, first=5)
    with pytest.raises(ValueError, match="foreign"):
        port.report_impact(replace(p.reports.last, attempt="another"))
    assert len(controller.receipts) == 1
    assert not port.submitted and not port.channel.sent


@pytest.mark.parametrize("check_site", [False, True])
def test_hybrid_bridge_forwards_without_claiming_a_spare(
    controller, tmp_path, monkeypatch, check_site
):
    """Exercise the two processes' actual file protocol. No outside job exists."""
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path
    import sys
    from threading import Thread
    from cluster_manager.node_management import slurm_manager
    from experiments.hybrid_grant import controller as bridge
    from adapters.metastack.shared import Shared

    referred = Mock(return_value="CHECKING")
    inspected = Mock(return_value="NORMAL")
    monkeypatch.setattr(Shared, "refer", referred)
    monkeypatch.setattr(Shared, "disposition", inspected)

    source = r.OUTPUT / "CCLD-RDMA-Balance/evidence/last/result/node-0/balance0b"
    run = tmp_path / "job"
    run.mkdir()
    job = start(source, run)
    p = job.ctx.sop_planner
    # Evidence may predate the controller binding, as in the hybrid driver.
    ingest(job, source, -1, 89)
    r.tick(job)
    assert p.reports.revision == 1 and p.reports.pending
    nodes = Mock(HOSTS=["a", "b", "c"], ATTEMPT=p.view.attempt, SHARED=tmp_path)
    monkeypatch.setitem(sys.modules, "nodes", nodes)
    monkeypatch.setitem(sys.modules, "controller", bridge)
    spec = spec_from_file_location(
        "offline_hybrid", Path(bridge.__file__).with_name("decision.py")
    )
    decision = module_from_spec(spec)
    spec.loader.exec_module(decision)
    # Substitute only the site and path dependencies of the private service.
    site = Mock(current_job_id="1")
    site.recovery_channel.return_value = SimpleNamespace(
        s=controller, job="1", sent=None
    )
    site.get_job_nodes.return_value = (True, list(bridge.ACTIVE))
    monkeypatch.setattr(slurm_manager, "SlurmMgr", Mock(return_value=site))
    expand = Mock()
    expand.reserve.return_value = "1"
    expand.inspect.return_value = (
        dict(JobState="RUNNING", JobName="hybrid", Restarts="0"),
        list(bridge.ACTIVE),
    )
    inventory = Mock()
    inventory.state.return_value = dict(State="ALLOCATED", GresUsed="gpu:8")
    monkeypatch.setitem(sys.modules, "expand", expand)
    monkeypatch.setitem(sys.modules, "inventory", inventory)
    for key, value in dict(
        SOP_POLICY="unified",
        SOP_RESERVED="1",
        SOP_PROTECT="0",
        CLUSTER_SCHEDULE="SLURM",
    ).items():
        monkeypatch.setenv(key, value)
    for directory in ("result", "bridge"):
        (tmp_path / directory).mkdir()
    monkeypatch.setattr(
        bridge,
        "Path",
        Mock(side_effect=lambda p: tmp_path / str(p).lstrip("/"), cwd=lambda: tmp_path),
    )
    (tmp_path / "ctld.log").touch()
    client = bridge.Client("/bridge")
    worker = Thread(target=bridge._serve, daemon=True)
    worker.start()
    client.ready(3)
    try:
        client.bind(**p.inbox.binding)
        with closing(
            Coordination(p, decision.StreamPort(client), "1", budget_ms=500)
        ) as s:
            if check_site:
                s.reports.future.result(4)
                s.assistance.request("reconcile_allocation", 89)
                s.assistance.future.result(4)
                ticket = "c" * 16
                assert s.port.refer("b", ["a", "b"], ticket) == "CHECKING"
                assert s.port.disposition("b", ticket) == "NORMAL"
                referred.assert_called_once_with("v0002", ["v0001", "v0002"], ticket)
                inspected.assert_called_once_with("v0002", ticket)
    finally:
        client.close()
        worker.join(timeout=3)
    assert not worker.is_alive() and not p.reports.pending and not p.assistance.pending
    assert [v["op"] for v in r.lines(tmp_path / "result/rpc.jsonl")] == [
        "bind",
        "impact",
        *(["assistance", "refer", "disposition"] if check_site else []),
        "close",
    ]
    entry = controller.receipts[-1]
    assert len(controller.receipts) == 1 + int(check_site)
    assert ("SOP3:HELP:" in entry.row) == check_site
    assert entry.count == entry.owner == 1 and entry.queue == 0 and entry.mail == "-"


def test_follow_verified_group_only(task, controller):
    p = task.ctx.sop_planner
    reports = p.reports
    token = "abcde123456789ab"
    reports.connect(controller.bind(p))
    reports.stopped(token, 50, 600, 12)
    reports.execution("shrink", token, 24, first=25)
    steps = SimpleNamespace(issue=None, expected_load=24, first_after_load=25)
    view = SimpleNamespace(
        attempt=p.view.attempt,
        epoch=p.view.epoch + 1,
        loaded=24,
        steps=steps,
        exits={},
        unavailable={},
    )
    inbox = SimpleNamespace(job=reports.job, view=view)

    def observe(step, grade=None, offset=0):
        steps.common = steps.updated = step
        steps.samples = step * 12 + offset
        reports.progress(
            inbox,
            dict(
                state=grade,
                source="training_log",
                first=step - 15,
                last=step,
                losses=[0.25, 0.27],
            ),
        )

    with closing(reports):
        observe(26)
        observe(39, "stable")  # includes cold start
        view.epoch += 1
        observe(52, "stable")
        view.epoch -= 1
        observe(52, "stable", offset=-1)
        steps.issue = "incomplete"
        observe(52, "stable")
        steps.issue = None
        assert reports.revision == 1
        observe(41, "degraded")
        observe(45, "degraded")
        observe(50)
        observe(61, "inconclusive")
        observe(65, "stable")
        observe(99, "stable")
        observe(100, "degraded")
    updates = r.lines(reports.path)
    assert [(x["common"], x["performance"]) for x in updates] == [
        (25, "pending"),
        (41, "degraded"),
        (50, "degraded"),
        (61, "degraded"),
        (65, "stable"),
    ]
    assert not reports.pending
    assert {x["operation"] for x in updates} == {token}
    assert [x.count for x in controller.receipts] == [1, 2, 3, 3, 4]
    assert "Replaying up to step 50" in controller.receipts[0].notice
    assert "Caught up to step 50" in controller.receipts[-1].notice


def test_frozen_watermark_and_dedup(controller):
    base = "SOP3:IMPACT:a/2/{}/123/abcdef0123456789/replace/resumed/41/{}/{}/-/-/-/{}/-"
    row = base.format(1, 42, "pending", 45)
    assert controller.send(row).count == controller.send(row).count == 1
    assert controller.send(base.format(2, 45, "pending", 43)).rc
    assert controller.send(base.format(2, 45, "pending", 45)).count == 2
    assert controller.send(base.format(3, 46, "stable", 45)).count == 3
    assert controller.send(base.format(4, 45, "pending", 45)).rc
    assert controller.send(base.format(4, 47, "pending", 45)).rc
    assert controller.send(base.format(4, 48, "stable", 45)).count == 3


def test_inconsistent_cursor_cannot_certify_catchup(task):
    reports = task.ctx.sop_planner.reports
    token = "1234567890abcdef"
    reports.stopped(token, step=50, samples=589, batch=12)
    reports.execution("replace", token, 24, first=25)
    assert reports.last.high_water is None
    assert reports.last.performance == "pending"
    assert reports.last.result == "resumed"
