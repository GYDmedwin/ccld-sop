"""Drive the registered manager. Tests supply evidence and mechanisms only."""

from contextlib import closing
from unittest.mock import Mock

import pytest

from adapters.coordination import Coordination
from tests.test_operations import prepared, deliver
from tests.test_sharing import approve, proofs, session
from tools.replay_benefit import ingest, r, start


@pytest.mark.parametrize("name", ["single0b", "balance0b"])
def test_archived_switch_receipt_does_not_trigger_a_second_command(tmp_path, name):
    source = r.OUTPUT / "CCLD-RDMA-Balance/evidence/last/result/node-0" / name
    job = start(source, tmp_path)
    p = job.ctx.sop_planner
    reader = Mock()
    with closing(Coordination(p, Mock(), "7", budget_ms=500)) as s:
        s.enable_execution(read_dp=reader)
        after = -1
        for step in (40, 41, 42, 89):
            ingest(job, source, after, step)
            after = step
            plan, _ = r.tick(job)
            assert plan["action"] == ("WAIT" if step == 41 else "CONTINUE")
            if step > 40:
                assert plan["transport"] == "frames_repaired"
            assert not s.proof and not s.activated and not s.hold
        reader.assert_not_called()
        assert not (tmp_path / "plan.json").exists()
        s.port.submit.assert_not_called()
        assert plan["training"] == ("stable" if name == "balance0b" else "degraded")


@pytest.mark.parametrize("local", [True, False])
def test_managed_checkpoint_dispatch(tmp_path, local):
    job, s = prepared(tmp_path, local=local)
    with closing(s):
        # Publishing a recommendation cannot stop any worker.
        assert s.planner.previous["mode"] == "plan_only"
        s.checkpoints.retire.assert_not_called()
        s.enable_execution()
        plan = r.tick(job)[0] if local else deliver(job, s)
        assert plan["mode"] == "managed"
        assert plan["action"] == ("RESTART_SAME" if local else "REPLACE")
        assert s.proof["first"] == 2 and s.proof["loaded"] == 1
        assert s.proof["hosts"] == tuple(plan["target"])
        assert s.proof["epoch"] == plan["epoch"] + 1
        if local:
            s.port.submit.assert_not_called()
            s.port.acknowledge.assert_not_called()
        else:
            s.port.acknowledge.assert_called_once()
        assert r.tick(job) == (plan, "NONE")
        s.checkpoints.retire.assert_called_once()
        s.checkpoints.launch.assert_called_once()
        with pytest.raises(ValueError, match="already consumed"):
            s.dispatch()


@pytest.mark.parametrize("case", ["writer", "token", "skipped", "absent", "shard"])
def test_no_success_on_partial_execution(tmp_path, case):
    job, s = prepared(tmp_path, case)
    with closing(s):
        s.enable_execution()
        with pytest.raises(ValueError):
            deliver(job, s)
        assert s.hold["reason"] == "restart_unconfirmed"
        assert not s.proof
        r.tick(job)
        s.checkpoints.retire.assert_called_once()
        s.port.acknowledge.assert_not_called()
        s.port.release.assert_not_called()


def test_missing_executor_cannot_issue_local_restart(tmp_path):
    job, s = prepared(tmp_path, "unbound", local=True)
    with closing(s):
        s.enable_execution(read_dp=Mock())
        plan, _ = r.tick(job)
        assert (
            plan["action"] == "WAIT" and plan["reason"] == "missing_checkpoint_executor"
        )
        assert not s.activated and not s.proof
        s.port.submit.assert_not_called()


@pytest.mark.parametrize("fault", ["state", "gradient", "retarget"])
def test_pair_cannot_confirm_empty_or_changed_plan(session, fault):
    plan = approve(session)

    def restart(action):
        if fault == "retarget":
            action["hosts"][1] = "other"
        rows = proofs(action)
        if fault != "retarget":
            for row in rows:
                row[fault] = ""
        return rows

    with pytest.raises(ValueError, match="inconsistent first step"):
        session.handover(plan, restart)
    assert session.approval["target"] == ["v0001", "v0006"]
    assert session.hold["reason"] == "invalid_first_commit"
    session.port.acknowledge.assert_not_called()
    session.port.release.assert_not_called()


@pytest.mark.parametrize("change", ["hold", "superseded", "epoch"])
def test_stale_publication_cannot_stop_old_writers(tmp_path, change, monkeypatch):
    job, s = prepared(tmp_path, local=True)
    with closing(s):
        p = s.planner
        s.enable_execution()
        dispatch = s.dispatch

        def intervene():
            if change == "hold":
                r.put(tmp_path / "hold.json", {})
            elif change == "epoch":
                p.inbox.binding["epoch"] += 1
            else:
                r.put(p.path, dict(p.previous, from_step=0))
            dispatch()

        monkeypatch.setattr(s, "dispatch", intervene)
        with pytest.raises(ValueError, match="stale"):
            r.tick(job)
        s.checkpoints.retire.assert_not_called()
        s.checkpoints.launch.assert_not_called()
        assert not s.activated and not s.proof
