"""Use the actual planner, supervisor callbacks, and two asynchronous receipts."""

from concurrent.futures import Future
from contextlib import closing
from unittest.mock import Mock
import json
import pytest

from tools.replay_cm import append, read, tick
from tests.test_cm import task, checkpoint, write, update, feed, EventType
from tests.test_operations import prepared
from tests.test_sharing import positive
from adapters.coordination import Coordination
from adapters.assistance import JobAssistance
from ccld_sop.policy import Action, Evidence, Plan
from experiments.q32.pair import retirement


@pytest.mark.parametrize(
    "payload, expected",
    [
        ("none", None),
        ("v0003", None),
        ("why-cancelled", "cancelled"),
        ("why-lease_expired", "lease_expired"),
        ("why-deadline", "deadline"),
    ],
)
def test_terminal_cause_never_authorizes_a_host(payload, expected):
    from cluster_manager.node_management.recovery_channel import RecoveryChannel
    from adapters.metastack.shared import Shared
    from ccld_sop.capacity import Request

    req = Request("1", "worker", 0, "a" * 16, 23, 0, 1, ("v0001",))
    port = Shared(Mock(current_job_id=1), req.retained, req.attempt, req.epoch)
    channel = port.channel
    channel.sent = req.request_id
    channel.decline_reason = RecoveryChannel.decline_reason
    for invalid in (
        "NO_CAPACITY:foreign:why-deadline",
        f"NO_CAPACITY:{req.request_id}:why-$",
    ):
        channel.s.run.return_value = invalid
        with pytest.raises(ValueError):
            port.cancel(req)
        assert channel.sent == req.request_id
    channel.s.run.return_value = f"NO_CAPACITY:{req.request_id}:{payload}"
    assert port.status(req) == "NO_CAPACITY"
    assert port.cancel(req) == expected
    assert channel.sent is None
    channel.readback.assert_not_called()
    channel.acknowledge.assert_not_called()


def test_no_usable_checkpoint_is_a_request_not_an_action(task):
    p = task.ctx.sop_planner
    with closing(Coordination(p, Mock(), "1", budget_ms=500)) as s:
        update(task, 1)
        write(task, 1, "process_exit", code=2)
        for _ in range(3):
            assert tick(task)[0]["reason"] == "no_recovery_point"
        row = p.assistance.last
        assert (
            row.state == "open"
            and row.common == 1
            and row.reason == "no_recovery_point"
        )
        assert row.revision == 1 and not p.reports.last
        assert read(p.root / "cm-status.json")["assistance"] == row.ticket
        checkpoint(task)
        assert tick(task)[0]["action"] == "RESTART_SAME"
        assert (
            p.assistance.last.state == "withdrawn"
            and p.assistance.last.ticket == row.ticket
        )
        assert not p.reports.last and not s.hold
        s.port.submit.assert_not_called()


def test_short_observation_gap_does_not_page(task):
    p = task.ctx.sop_planner
    with closing(Coordination(p, Mock(), "1", budget_ms=500)):
        update(task, 1)
        tick(task)
        feed(task, EventType.LOG_MONITOR, type="hang", cur_iter=1)
        assert tick(task)[0]["action"] == "WAIT"
        update(task, 2)
        assert tick(task)[0]["action"] == "CONTINUE"
        assert not p.assistance.last and not p.reports.last


@pytest.mark.parametrize("failure", ["timeout", "capacity", "foreign"])
def test_hard_loss_blocker_saves_the_same_handoff_without_restart(tmp_path, failure):
    job, s = prepared(tmp_path)
    p = s.planner
    with closing(s):
        s.enable_execution()
        s.port.readback.return_value = None
        tick(job)
        assert not p.assistance.last
        s.port.submit.assert_called_once()
        if failure == "timeout":
            s.port.readback.side_effect = TimeoutError
        else:
            s.port.readback.return_value = dict(
                status="NO_CAPACITY",
                request=s.need.request_id if failure == "capacity" else "foreign",
            )
        for _ in range(2):
            assert tick(job)[0]["action"] == "WAIT"
        row = p.assistance.last
        assert (
            row.revision == 1
            and row.state == "open"
            and row.request == s.need.request_id
        )
        assert (
            row.reason
            == s.hold["reason"]
            == ("capacity_exhausted" if failure == "capacity" else "handoff_unknown")
        )
        assert not p.reports.last and not s.activated
        assert JobAssistance(p.inbox).last == row
        s.checkpoints.retire.assert_not_called()
        s.checkpoints.launch.assert_not_called()
        s.port.submit.assert_called_once()
        s.port.acknowledge.assert_not_called()


@pytest.mark.parametrize("failure", ["allocation", "checkpoint", "none"])
def test_recheck_after_fencing_before_launch(tmp_path, failure):
    job, s = prepared(tmp_path, local=True)
    with closing(s):
        p = s.planner
        s.enable_execution()
        old = s.checkpoints.layout

        def retire(command):
            assert command["old_epoch"] + 1 == command["epoch"]
            assert tuple(command["old_instances"]) == old.instances
            # Mutating a callback argument cannot redirect the new generation.
            command["hosts"][0] = "elsewhere"
            command["devices"][0] = "7"
            if failure == "allocation":
                s.port.reconcile.side_effect = ValueError("allocation changed")
            if failure == "checkpoint":
                (tmp_path / "ckpt/iter_0000001/rank.pt").unlink()
            return old.instances

        s.checkpoints.retire.side_effect = retire
        if failure == "none":
            tick(job)
            (launched,) = s.checkpoints.launch.call_args.args
            assert (
                tuple(launched["devices"]) == old.devices
                and tuple(launched["hosts"]) == old.hosts
            )
            assert s.proof["first"] == 2 and not p.assistance.last
        else:
            with pytest.raises(
                ValueError, match="allocation changed|checkpoint disappeared"
            ):
                tick(job)
            assert s.hold and p.assistance.last.request == p.reports.last.operation
            assert p.reports.last.result == "unconfirmed"
            assert p.assistance.last.state == "open"
            tick(job)
            s.checkpoints.launch.assert_not_called()
            s.port.acknowledge.assert_not_called()
            s.port.release.assert_not_called()
        s.checkpoints.retire.assert_called_once()
        s.port.submit.assert_not_called()


def test_second_failure_waits_for_optional_receipt_then_replans(tmp_path):
    m, s = prepared(tmp_path, optional=True)
    with closing(s):
        p = s.planner
        hosts = tuple(p.view.instances[i]["host"] for i in range(16))
        s.profile["bottleneck_host"] = "b"
        s.enable_execution()
        facts = Evidence(hosts, 1)
        live = Plan(Action.CONTINUE, "progress_confirmed", hosts, "live")
        s.evaluate(facts, live, positive())
        req = s.move
        assert req and req.minimum == 0
        delivery = Future()
        s.port.status.return_value = "OFFER"
        s.port.async_readback = True
        s.port.readback.side_effect = lambda: delivery.result(timeout=3)
        s.poll()
        s.evaluate(facts, live, positive())
        try:
            append(
                tmp_path / "events/p0_15.jsonl",
                dict(
                    **p.inbox.binding,
                    kind="process_exit",
                    instance="p0_15",
                    rank=15,
                    pid=115,
                    host="b",
                    code=3,
                ),
            )
            assert tick(m)[0]["reason"] == "pending_delivery"
            assert not s.activated and not p.assistance.last
            s.checkpoints.retire.assert_not_called()
            s.port.release.assert_not_called()
            m.slurm_mgr.assigned.append("c")
            s.port.release.side_effect = lambda *a: m.slurm_mgr.assigned.remove("c")
            delivery.set_result(
                dict(
                    status="DELIVERED",
                    request=req.request_id,
                    new_host="c",
                    allocation=["a", "b", "c"],
                )
            )
            s.receiving.result(timeout=2)
            assert tick(m)[0]["reason"] == "recheck_after_return"
            s.checkpoints.retire.assert_not_called()
            s.port.release.assert_called_once_with(req, "c", ["a", "b"])
            assert not s.move and not s.hold and not p.reports.last
            assert tick(m)[0]["action"] == "RESTART_SAME"
            assert s.proof["first"] == 2 and p.reports.last.action == "restart"
            s.port.acknowledge.assert_not_called()
        finally:
            delivery.cancel()


@pytest.mark.parametrize(
    "bad",
    [
        {"attempt": "stale"},
        {"job": "another"},
        {"epoch": 0},
        {"epoch": True},
        {"epoch": 2},
        {"request": "x"},
        {"checkpoint": 104},
        {"hosts": ["a", "a"]},
        {"hosts": 42},
    ],
)
def test_worker_ignores_foreign_or_obsolete_stop(tmp_path, bad):
    current = dict(job="1", attempt="now", epoch=0, hosts=["a", "b"])
    instruction = dict(current, epoch=1, request="a" * 16, checkpoint=72)
    gate = tmp_path / "retire.json"
    assert not retirement(gate, current, 80)
    gate.write_text(json.dumps(dict(instruction, **bad)))
    assert not retirement(gate, current, 80)
    gate.write_text(json.dumps(instruction))
    assert retirement(gate, current, 80) == instruction["request"]


def test_unbound_surplus_inventory_cannot_start_a_group(tmp_path):
    old, s = prepared(tmp_path, local=True)
    with closing(s):
        s.enable_execution()
        old.slurm_mgr.assigned[:] = ["a", "c"]
        old.slurm_mgr.passed.add("c")
        s.planner.refresh = True
        plan, _ = tick(old)
        assert plan["reason"] == "reconcile_allocation"
        assert s.assistance.last.reason == "reconcile_allocation"
        s.checkpoints.retire.assert_not_called()
        s.port.submit.assert_not_called()
        assert not s.hold and not s.activated


def test_managed_stop_needs_current_exclusive_claim(tmp_path):
    current = dict(job="1", attempt="now", epoch=0, hosts=["a", "b"])
    instruction = dict(
        current, epoch=1, hosts=["a", "c"], request="a" * 16, checkpoint=72
    )
    gate = tmp_path / "retire.json"
    gate.write_text(json.dumps(instruction))
    (tmp_path / "manager.json").write_text(json.dumps(dict(job="1")))
    assert not retirement(gate, current, 88)
    approval = dict(
        job="1",
        attempt="now",
        epoch=0,
        original=["a", "b"],
        target=["a", "c"],
        request="a" * 16,
        action="REPLACE",
        from_step=72,
    )
    claim = tmp_path / ("handover-" + "a" * 16 + ".json")
    for invalid in (
        {"from_step": 80},
        {"original": ["b", "a"]},
        {"target": ["a", "d"]},
        {"request": "b" * 16},
        {"epoch": 1},
        {"action": "CONTINUE"},
    ):
        claim.write_text(json.dumps(dict(approval, **invalid)))
        assert not retirement(gate, current, 88)
    claim.write_text(json.dumps(approval))
    assert retirement(gate, current, 88) == instruction["request"]


@pytest.mark.parametrize(
    "fault",
    ["none", "membership", "stale_reply", "delivery_only", "wrong_owner", "busy"],
)
def test_single_confirmation_after_uncertain_write(fault):
    from cluster_manager.node_management.recovery_channel import RecoveryChannel

    channel = object.__new__(RecoveryChannel)
    req = "d" * 16
    channel.job, channel.sent, channel.kept = "1", req, ["v0001"]
    channel.verify = Mock()
    channel.s = Mock()
    if fault == "membership":
        channel.verify.side_effect = [{}, ValueError("allocation changed")]
    expected = f"VERIFIED:{req}:v0003"
    reply = {
        "stale_reply": "VERIFIED:" + "a" * 16 + ":v0003",
        "delivery_only": f"DELIVERED:{req}:v0003",
    }.get(fault, expected)
    channel.s.run.side_effect = [TimeoutError("write reply lost"), reply, "row"]
    channel.s.fields.return_value = dict(
        State="ALLOCATED+COMPLETING" if fault == "busy" else "ALLOCATED",
        Comment="SOP2/VERIFIED/2" if fault == "wrong_owner" else "SOP2/VERIFIED/1",
    )
    plan = dict(
        request=req, mode="replace", failed=1, rank_to_host={"0": "v0001", "1": "v0003"}
    )
    if fault == "none":
        assert channel.acknowledge(plan) == expected
    else:
        with pytest.raises(ValueError):
            channel.acknowledge(plan)
    assert channel.verify.call_count == 2
    writes = [
        call.args
        for call in channel.s.run.call_args_list
        if call.args[:2] == ("scontrol", "update")
    ]
    assert writes == [("scontrol", "update", "JobId=1", "Comment=ACK2:" + req)]
