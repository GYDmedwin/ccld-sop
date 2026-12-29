"""Run actual analyzer output and unrelated producer evidence through the inbox."""

import pytest

from tests.test_cm import task, update
from tools.replay_cm import append, create_inbox, tick
from adapters.runtime import RuntimeInbox
from cluster_manager.event.event_bus import Event, EventType
from ccld.analyzer.ccld_analyze import admission_mismatch, completed_mismatch


def observe(task, item):
    inbox = task.ctx.sop_inbox
    append(inbox.root / "watch/watch.jsonl", {**inbox.binding, **item})
    tick(task)
    return inbox.requirement_conflict


def mismatch():
    states = {
        r: dict(event="entered", op="AllReduce", count=10 + r, datatype="float32")
        for r in (0, 1)
    }
    return dict(
        admission_mismatch("c", 1, states, 2),
        rank_mapping_status="verified", comm_members=[0, 1], parallel_domain="DP",
        domain_source="member_layout", global_roots=[],
    )


def test_conflicting_requirements_without_attribution(task):
    update(task, 1)
    row = mismatch()
    assert row["kind"] == "undetermined"
    assert observe(task, row)
    (event,) = task.ctx.sop_planner.runtime_updates
    assert event.symptom == "requirement_conflict" and event.ranks == ()
    assert not task.ctx.sop_inbox.view.alerts
    assert observe(task, row)
    assert not task.ctx.sop_planner.runtime_updates


def test_analyzer_minority_finding_lasts_one_generation(tmp_path):
    def start(epoch):
        root = tmp_path / str(epoch)
        root.mkdir()
        create_inbox(
            root, dict(job="train", attempt="a", epoch=epoch),
            dict(world_size=3, groups=[dict(axis="DP", ranks=[0, 1, 2])]),
        )
        return RuntimeInbox(root, "train", local_hardware=False)

    inbox = start(0)
    states = {
        r: dict(event="entered", op="AllReduce", count=int(r == 1), datatype="float32")
        for r in (0, 1, 2)
    }
    row = dict(
        admission_mismatch("c", 1, states, 3), **inbox.binding,
        comm_members=[0, 1, 2], global_roots=[1], parallel_domain="DP",
        rank_mapping_status="verified", domain_source="member_layout",
    )
    assert row["kind"] == "H2"
    event = Event(EventType.RECOVERY_EVIDENCE, row)
    inbox.receive(event)
    assert inbox.requirement_conflict
    assert {e.symptom for e in inbox.take_anomalies()} == {"wait", "requirement_conflict"}
    fresh = start(1)
    fresh.receive(event)
    assert not fresh.requirement_conflict and not fresh.take_anomalies()


def test_other_verified_producer(task):
    row = dict(
        job="train", kind="requirement_conflict", verified=True,
        expected="schema-A", observed="schema-B",
    )
    for invalid in (
        dict(verified=False), dict(verified=1), dict(observed="schema-A"),
        dict(expected=None), dict(job="foreign"), dict(epoch=True), dict(epoch=2),
        dict(attempt="other"), dict(provisional=True),
    ):
        assert not observe(task, dict(row, **invalid))
    assert observe(task, row)
    (event,) = task.ctx.sop_planner.runtime_updates
    assert event.symptom == "requirement_conflict"
    assert not hasattr(event, "expected")


@pytest.mark.parametrize("change", [
    dict(kind="H2", operation_signature_groups=[]),
    dict(provisional=True), dict(blocked_by_op_count=0), dict(observed_after_completion=True),
    dict(rank_mapping_status="conflict"), dict(comm_members=[0, 0]), dict(epoch=2),
    dict(category="coverage_gap"), dict(missing_ranks=[1]), dict(unknown_ranks=[0]),
    dict(operation_signature_groups=[None, None]),
])
def test_partial_or_unscoped_evidence_does_not_establish_conflict(task, change):
    assert not observe(task, dict(mismatch(), **change))


def test_distinct_signatures_require_full_nonoverlapping_coverage(task):
    row = mismatch()
    groups = row["operation_signature_groups"]
    groups[1]["ranks"] = [0]
    assert not observe(task, row)
    groups[1]["ranks"] = [1]
    groups[1]["signature"] = groups[0]["signature"]
    assert not observe(task, row)


def test_execution_plan_variation_alone_is_not_an_api_conflict(task):
    states = {
        r: dict(
            event="complete", op="AllReduce", count=12, datatype="float32",
            algorithm=alg, protocol="Simple", reduction_op="sum",
        )
        for r, alg in enumerate(("Tree", "Ring"))
    }
    assert not observe(task, dict(mismatch(), **completed_mismatch("c", 1, states, 2)))
    states[1]["reduction_op"] = "max"
    assert observe(task, dict(mismatch(), **completed_mismatch("c", 2, states, 2)))
