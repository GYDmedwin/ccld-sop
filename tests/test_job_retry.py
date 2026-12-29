"""Exercise the manager and the existing actuator without prescribing their plan."""

from contextlib import closing
from unittest.mock import Mock

import pytest

from adapters.coordination import Coordination
from ccld_sop.policy import Action, Evidence, Resources, decide
from tests.test_cm import task, checkpoint, feed, observe, update, write
from tests.test_operations import prepared
from tools.replay_cm import EventType, append, lines, manager, put, read, tick


@pytest.mark.parametrize("progress,expected", [
    (None, "retry_no_progress"), (9, "retry_no_progress"),
    (10, "retry_no_progress"), (11, "original_hosts_rechecked"),
])
def test_restart_must_pass_prior_frontier(progress, expected):
    facts = Evidence(("a", "b"), progress, True, 8, retry_through=10)
    plan = decide(facts, Resources(ready=frozenset({"a", "b"})))
    assert plan.reason == expected
    assert (plan.action == Action.RESTART) == (progress == 11)


def test_new_hardware_loss_independently_changes_the_plan():
    # Moving away from a confirmed failed host is not an unchanged retry.
    facts = Evidence(("a", "b"), 5, True, 4, retry_through=8)
    resources = Resources(frozenset({"a", "c"}), frozenset({"b"}), ("c",))
    assert decide(facts, resources).action == Action.REPLACE


@pytest.mark.parametrize("exit_first", [True, False])
def test_confirmed_conflict_blocks_unchanged_launch_and_uses_existing_ticket(task, exit_first):
    p = task.ctx.sop_planner
    update(task, 1)
    checkpoint(task)
    if exit_first:
        write(task, 0, "process_exit", code=7)
    with closing(Coordination(p, Mock(), "1", budget_ms=100)) as session:
        for _ in range(2):
            feed(task, EventType.RECOVERY_EVIDENCE, kind="requirement_conflict",
                 verified=True, expected="abc", observed="def")
            plan, _ = tick(task)
            assert (plan["action"], plan["reason"]) == ("WAIT", "unchanged_input_conflict")
            assert p.assistance.last.state == "open"
        assert p.assistance.revision == 1 and not p.reviews
        assert not session.need and not session.activated and not session.hold
        session.port.submit.assert_not_called()
        assert read(p.root / "cm-status.json")["follow_up"]["owner"] == "user"


def test_temporary_wait_during_replay_resolves_without_a_ticket(task):
    p = task.ctx.sop_planner
    p.inbox.retry_through = 10
    with closing(Coordination(p, Mock(), "1", budget_ms=100)):
        update(task, 1)
        checkpoint(task)
        tick(task)
        feed(task, EventType.LOG_MONITOR, type="hang", cur_iter=1)
        assert tick(task)[0]["action"] == "WAIT"
        update(task, 2)
        assert tick(task)[0]["action"] == "CONTINUE"
        assert not p.assistance.last


def test_hang_after_restart_needs_positive_coverage(task):
    p = task.ctx.sop_planner
    p.inbox.retry_through = 1
    checkpoint(task)
    update(task, 1)
    tick(task)
    feed(task, EventType.LOG_MONITOR, type="hang", cur_iter=1)
    p.progress_at -= 3600
    assert tick(task)[0]["reason"] == "step_observation_unknown"
    for rank in (0, 1):
        observe(task, rank)
    assert tick(task)[0]["reason"] == "retry_no_progress"


def test_manager_reconstruction_does_not_replenish_retry(tmp_path):
    old, session = prepared(tmp_path, local=True)
    with closing(session):
        assert "restart" not in read(tmp_path / "manifest.json")
        session.enable_execution()
        # Advance the previously stopped writers' verified progress in this
        # fixture via their real step receipts before activation.
        for file in (tmp_path / "steps").glob("*.jsonl"):
            first = lines(file)[0]
            for i in (2, 3):
                append(file, dict(first, iteration=i, consumed_samples=i * 128))
        assert tick(old)[0]["action"] == "RESTART_SAME"
    root = tmp_path / "new"
    meta = read(root / "manifest.json")
    marker = meta["restart"]
    assert marker["high_water"] == 3 and marker["basis"] == 1
    new = manager(root, old.slurm_mgr)
    feed(new, EventType.LOG_MONITOR, type="checkpoint_loaded", iteration=1,
         path=str(tmp_path / "ckpt"))
    path = root / "events/p1_0.jsonl"
    append(path, dict(lines(path)[0], kind="process_exit", code=99))
    assert tick(new)[0]["reason"] == "retry_no_progress"
    put(root / "manifest.json", dict(meta, restart=dict(marker, attempt="other")))
    with pytest.raises(ValueError, match="restart history"):
        manager(root, old.slurm_mgr)


def test_failed_handoff_is_not_a_verified_retry(tmp_path):
    job, session = prepared(tmp_path, "skipped", local=True)
    with closing(session):
        session.enable_execution()
        with pytest.raises(ValueError, match="unverified restart"):
            tick(job)
        assert session.hold["reason"] == "restart_unconfirmed"
        assert "restart" not in read(tmp_path / "new/manifest.json")


@pytest.mark.parametrize("stream", ["watch", "steps"])
def test_unread_evidence_defers_the_restart_and_the_notice(task, stream):
    p = task.ctx.sop_planner
    checkpoint(task)
    write(task, 1, "process_exit", code=7)
    if stream == "watch":
        path = p.root / "watch/watch.jsonl"
        row = dict(p.inbox.binding, kind="requirement_conflict",
                   expected="v1", observed="v2")
        for _ in range(256):
            append(path, dict(row, verified=False))
        append(path, dict(row, verified=True))
    else:
        p.inbox.retry_through = 256
        for i in range(1, 258):
            update(task, i)
    with closing(Coordination(p, Mock(), "1", budget_ms=100)):
        assert tick(task)[0]["reason"] == "reading_retry_evidence"
        assert not p.assistance.last
        assert tick(task)[0]["reason"] == (
            "unchanged_input_conflict" if stream == "watch" else "original_hosts_rechecked"
        )
