"""Controller checks on a real RDMA stream with hypothetical resource evidence."""

import pytest
from tools.replay_benefit import (
    ARCHIVE,
    SCENARIO,
    ingest,
    inspect,
    offer,
    project,
    record_checkpoint,
    start,
    r,
)
from adapters.performance import history


@pytest.fixture
def task(tmp_path):
    d = ARCHIVE / "evidence/last/result/node-0/balance0b"
    m = start(d, tmp_path, scenario=True)
    ingest(m, d, -1, 89)
    plan, b = inspect(m)
    assert plan["training"] == "stable" and b["verdict"] == "no_offer"
    project(m, 1800, b["rates"]["current"])
    return m


def test_compare_then_revoke_and_recheck(task):
    offer(task)
    assert inspect(task)[1]["verdict"] == "no_checkpoint_candidate"
    record_checkpoint(task, 89)
    plan, b = inspect(task)
    assert plan["action"] == "REPLACE" and plan["reason"] == "earlier_completion"
    assert plan["from_step"] == 89 and plan["target"].count("spare-X") == 8
    assert b["required_tps"] == pytest.approx(13727.15, abs=0.01)
    assert r.tick(task)[1] == "NONE" and task.slurm_mgr.probes == 1
    task.slurm_mgr.assigned.remove("spare-X")
    task.event_bus.publish(
        r.Event(r.EventType.NHC_MONITOR, {"type": "fault", "abnormal_nodes": []})
    )
    p, b = inspect(task)
    assert p["action"] == "CONTINUE" and b["verdict"] == "no_usable_grant"


def test_unknown_or_unidentified_stays(task):
    record_checkpoint(task, 89)
    for args, verdict in [
        (dict(ratios=()), "no_comparable_replacements"),
        (dict(bottleneck_host=None), "unverified_bottleneck"),
        (dict(update=88), "stale_offer"),
        (dict(epoch=9), "stale_offer"),
        (dict(wait=-1), "invalid_performance_input"),
        (dict(pause=2000), "too_late"),
    ]:
        offer(task, **args)
        p, b = inspect(task)
        assert p["action"] == "CONTINUE" and b["verdict"] == verdict
    assert task.slurm_mgr.probes == 0
    offer(task)
    task.log_monitor.train_samples = 0
    assert inspect(task)[1]["verdict"] == "unknown_work"


def test_same_job_changed_horizon_and_cost(task):
    record_checkpoint(task, 89)
    offer(task, wait=60)
    p, b = inspect(task)
    assert p["action"] == "CONTINUE" and b["saved_s"] < 0
    offer(task, wait=1)
    p, b = inspect(task)
    assert p["action"] == "CONTINUE" and b["verdict"] == "await_capacity_while_training"
    offer(task)
    assert inspect(task)[0]["action"] == "REPLACE"
    project(task, 600, b["rates"]["current"])
    p, b = inspect(task)
    assert p["action"] == "CONTINUE" and b["required_tps"] > b["rates"]["before"]


def test_mandatory_check_survives_offer_removal(task):
    record_checkpoint(task, 89)
    site = task.slurm_mgr
    site.passed.remove(site.active[1])
    site.failed.add(site.active[1])
    offer(task)
    p, b = inspect(task)
    assert (
        b["verdict"] == "mandatory_recovery" and p["reason"] == "original_capacity_lost"
    )
    assert p["target"][:8] == p["original"][:8]
    (task.ctx.sop_inbox.root / "switch-offer.json").unlink()
    assert inspect(task)[0] == p


def test_process_exit_preempts_gain(task):
    record_checkpoint(task, 89)
    offer(task)
    assert inspect(task)[0]["action"] == "REPLACE"
    inbox = task.ctx.sop_inbox
    proc = inbox.view.instances[0]
    task.event_bus.publish(
        r.Event(
            r.EventType.RECOVERY_EVIDENCE,
            dict(**inbox.binding, **proc, rank=0, kind="process_exit", code=2),
        )
    )
    p, b = inspect(task)
    assert p["action"] == "RESTART_SAME" and b is None


def test_no_observations_from_controls_current_run_or_different_profile():
    x = dict(
        profile=SCENARIO,
        attempt="previous",
        kind="replacement",
        before_tps=13000,
        after_tps=12100,
    )
    rows = [
        dict(x, attempt="control", kind="healthy"),
        dict(x, attempt="current"),
        dict(x, attempt="other", profile="different"),
        x,
        x,
    ]
    assert list(history(dict(profile=SCENARIO, attempt="current", history=rows))) == [
        (13000, 12100)
    ]
