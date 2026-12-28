"""CM tests use its ordinary inbox, event bus, state machine and command dispatcher."""

import time
from unittest.mock import patch
from tools.replay_cm import (
    Site,
    manager,
    tick,
    append,
    put,
    create_inbox,
    restore_rdma,
    Event,
    EventType,
    OUTPUT,
    read,
    lines,
)
import pytest


@pytest.fixture
def task(tmp_path):
    meta = dict(
        job="train",
        attempt="attempt1",
        epoch=3,
        step_receipts=True,
        checkpoint=str(tmp_path / "ckpt"),
    )
    create_inbox(
        tmp_path, meta, dict(world_size=2, groups=[dict(axis="DP", ranks=[0, 1])])
    )
    site = Site(["a", "b"], ["a", "b", "c"], ["a", "b", "c"])
    m = manager(tmp_path, site)
    for i in (0, 1):
        write(m, i, "process_start")
    return m


def write(m, rank, kind, **values):
    b = m.ctx.sop_inbox
    item = dict(
        **b.binding,
        instance=f"p{rank}",
        host="ab"[rank],
        rank=rank,
        pid=100 + rank,
        kind=kind,
    )
    item.update(values)
    folder = "steps" if kind == "step_end" else "events"
    append(b.root / folder / (item["instance"] + ".jsonl"), item)


def update(m, i, skipped=False):
    for r in (0, 1):
        write(m, r, "step_end", iteration=i, consumed_samples=4 * i, skipped=skipped)


def feed(m, type_, **payload):
    m.event_bus.publish(Event(type_, {**m.ctx.sop_inbox.binding, **payload}))


def checkpoint(m, i=1):
    folder = m.ctx.sop_inbox.view.checkpoint / f"iter_{i:07d}"
    folder.mkdir(parents=True, exist_ok=True)
    data = folder / "rank.pt"
    data.write_bytes(b"fixture")
    feed(
        m,
        EventType.LOG_MONITOR,
        type="checkpoint_saved",
        iteration=i,
        path=str(folder.parent),
    )
    return data


def test_progress_after_hang(task):
    update(task, 1)
    assert tick(task)[0]["action"] == "CONTINUE"
    feed(task, EventType.LOG_MONITOR, type="hang", cur_iter=1)
    assert tick(task)[0]["action"] == "WAIT"
    update(task, 2, True)
    assert tick(task)[0]["action"] == "WAIT"
    update(task, 3)
    assert tick(task)[0]["action"] == "CONTINUE"
    feed(task, EventType.LOG_MONITOR, type="hang", cur_iter=1)
    assert tick(task)[1] == "NONE"
    assert task.slurm_mgr.probes == 0


def test_old_generation_cannot_evict(task):
    update(task, 1)
    write(task, 1, "process_exit", code=-9, epoch=2)
    feed(task, EventType.NHC_MONITOR, type="fault", abnormal_nodes=["a"], epoch=2)
    assert tick(task)[0]["action"] == "CONTINUE"


def test_closed_alert_needs_later_progress(task):
    update(task, 1)
    tick(task)
    key = dict(comm_hash="comm", op_count=1)
    feed(task, EventType.RECOVERY_EVIDENCE, kind="H1", **key)
    assert tick(task)[0]["action"] == "WAIT"
    feed(task, EventType.RECOVERY_EVIDENCE, kind="resolved", **key)
    assert tick(task)[0]["action"] == "WAIT"
    update(task, 2)
    assert tick(task)[0]["action"] == "CONTINUE"


def test_exit_not_blacklist_and_duplicate_not_reissued(task):
    update(task, 1)
    checkpoint(task)
    feed(
        task,
        EventType.LOG_MONITOR,
        type="exit",
        data={"type": "root_cause", "host": "b"},
    )
    write(task, 1, "process_exit", code=2)
    p, c = tick(task)
    assert (
        c == "PUBLISH_PLAN"
        and p["action"] == "RESTART_SAME"
        and p["target"] == ["a", "b"]
    )
    assert p["from_step"] == 1
    write(task, 1, "process_exit", code=2)
    assert tick(task)[1] == "NONE"
    assert task.slurm_mgr.banned == set()


def test_health_arrives_later_and_spare_revoked(task):
    update(task, 1)
    checkpoint(task)
    write(task, 0, "process_exit", code=-9)
    task.slurm_mgr.passed.clear()
    assert tick(task)[0]["action"] == "WAIT"
    task.slurm_mgr.passed.update(["b", "c"])
    feed(task, EventType.NHC_MONITOR, type="fault", abnormal_nodes=["a"])
    plan, _ = tick(task)
    assert plan["action"] == "REPLACE" and plan["target"] == ["c", "b"]
    task.slurm_mgr.assigned.remove("c")
    feed(task, EventType.NHC_MONITOR, type="fault", abnormal_nodes=["a"])
    assert tick(task)[0]["reason"] == "no_authorized_spare"


def test_confirmed_node_loss_while_process_alive(task):
    update(task, 1)
    checkpoint(task)
    feed(task, EventType.NHC_MONITOR, type="fault", abnormal_nodes=["a"])
    assert tick(task)[0]["action"] == "REPLACE"


def test_old_checkpoint_removed(task):
    update(task, 1)
    data = checkpoint(task)
    tick(task)
    data.unlink()
    write(task, 1, "process_exit", code=-9)
    assert tick(task)[0]["reason"] == "no_recovery_point"


def test_training_conflict_blocks_restart(task):
    checkpoint(task)
    for r in (0, 1):
        write(task, r, "step_end", iteration=1, skipped=False, consumed_samples=4 + r)
    write(task, 1, "process_exit", code=-9)
    assert tick(task)[0]["action"] == "WAIT"


def test_timeout_rechecks_without_second_alarm(task):
    update(task, 1)
    checkpoint(task)
    tick(task)
    feed(task, EventType.LOG_MONITOR, type="hang", cur_iter=1)
    assert tick(task)[0]["action"] == "WAIT"
    task.ctx.sop_planner.progress_at -= 3600
    assert tick(task)[0]["reason"] == "step_observation_unknown"
    assert task.slurm_mgr.probes == 0
    for rank in range(2):
        observe(task, rank)
    assert tick(task)[0]["action"] == "RESTART_SAME"


def test_blacklisted_or_unallocated_spare_not_selected(task):
    checkpoint(task)
    task.slurm_mgr.banned.add("c")
    feed(task, EventType.NHC_MONITOR, type="fault", abnormal_nodes=["a"])
    assert tick(task)[0]["reason"] == "no_authorized_spare"


def test_no_allocation_on_uncertain_slurm(task):
    checkpoint(task)
    write(task, 1, "process_exit", code=-9)
    with patch.object(task.slurm_mgr, "get_job_nodes", return_value=(False, [])):
        assert tick(task)[0]["reason"] == "verify_original_hosts"


def test_new_generation_requires_new_inbox(task):
    update(task, 1)
    tick(task)
    b = task.ctx.sop_inbox
    meta = read(b.root / "manifest.json")
    put(b.root / "manifest.json", dict(meta, epoch=4))
    with pytest.raises(ValueError):
        manager(b.root, task.slurm_mgr)


@pytest.mark.parametrize("name", ["balance0b", "single0b"])
def test_streamed_repair(tmp_path, name):
    # No future records may be used to continue at step 41.
    d = OUTPUT / "CCLD-RDMA-Balance" / "evidence/last/result/node-0" / name
    from tools.replay_benefit import start, ingest

    m = start(d, tmp_path)
    prev = -1
    for horizon in [40, 41, 42, 89]:
        ingest(m, d, prev, horizon)
        prev = horizon
        plan, _ = tick(m)
        assert plan["action"] == ("WAIT" if horizon == 41 else "CONTINUE"), (
            horizon,
            plan,
        )
        if horizon > 40:
            assert plan["transport"] == "frames_repaired"
    assert plan["training"] == ("degraded" if name == "single0b" else "stable")
    assert m.slurm_mgr.probes == 0


@pytest.mark.parametrize("alarm_first", [True, False])
def test_delayed_alert_does_not_restart_twice(task, alarm_first):
    update(task, 1)
    checkpoint(task)
    tick(task)

    def alert():
        feed(task, EventType.RECOVERY_EVIDENCE, kind="H1", comm_hash="dp", op_count=9)

    if alarm_first:
        alert()
        assert tick(task)[0]["action"] == "WAIT"
    write(task, 1, "process_exit", code=-9)
    p, cmd = tick(task)
    assert p["action"] == "RESTART_SAME" and cmd == "PUBLISH_PLAN"
    alert()
    assert tick(task) == (p, "NONE")


def test_missing_delivery_with_later_training_evidence(tmp_path):
    d = OUTPUT / "CCLD-RDMA-Balance/evidence/last/result/node-0/single0b"
    active = restore_rdma(d, tmp_path)
    target = tmp_path / "transport-8.jsonl"
    records = lines(target)
    target.write_text("")
    missing = next(item for item in records if item["event"] == "delivered")
    for item in records:
        if item is not missing:
            append(target, item)
    m = manager(tmp_path, Site(active, active))
    p, _ = tick(m)
    assert m.ctx.sop_planner.updated == 96
    assert p["action"] == "WAIT" and p["transport"] == "unconfirmed"
    reports = m.ctx.sop_planner.reports
    assert not reports.path.exists()
    append(target, missing)
    p, _ = tick(m)
    assert p["action"] == "CONTINUE" and p["transport"] == "frames_repaired"
    assert reports.last.result == "resumed"
    target.write_text("")
    p, _ = tick(m)
    assert p["action"] == "WAIT" and p["transport"] == "unconfirmed"
    assert reports.revision == 1


def test_different_job_same_epoch(task):
    update(task, 1)
    write(task, 0, "process_exit", job="other-job", code=-9)
    feed(
        task, EventType.NHC_MONITOR, type="fault", job="other-job", abnormal_nodes=["a"]
    )
    assert tick(task)[0]["action"] == "CONTINUE"
    assert task.slurm_mgr.probes == 0


def test_original_pool_and_runtime_context(tmp_path, monkeypatch):
    """Use a real on-disk CM node pool. Only the external site effects are stubbed."""
    from tools.replay_cm import cm, RunState
    from cluster_manager.node_management import node_pool
    from cluster_manager.node_management.node_blacklist_manager import (
        BlacklistConfig,
        BlacklistManager,
    )
    from unittest.mock import Mock

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CCLD_SOP_DIR", str(tmp_path))
    monkeypatch.setenv("CCLD_SOP_Q2", "plan")
    monkeypatch.setattr(cm.global_config, "WORK_DIR", str(tmp_path))
    monkeypatch.setattr(cm.global_config, "FEISHU_WEBHOOK_URL", "")
    (tmp_path / "workspace").mkdir()
    create_inbox(
        tmp_path,
        dict(
            job="train",
            attempt="attempt1",
            epoch=3,
            step_receipts=True,
            checkpoint=str(tmp_path / "ckpt"),
        ),
        dict(world_size=2, groups=[dict(axis="DP", ranks=[0, 1])]),
    )
    (tmp_path / "hostfile").write_text("a\nb\nc\n")
    blacklist = BlacklistManager(
        BlacklistConfig(
            persistence_path=str(tmp_path / "blacklist.json"),
            persistence_backup_path=str(tmp_path / "backup.json"),
        )
    )
    monkeypatch.setattr(BlacklistManager, "get_instance", Mock(return_value=blacklist))
    monkeypatch.setattr(blacklist, "start", Mock())
    monkeypatch.setattr(cm.NodePoolProxy, "start_monitor", Mock())
    monkeypatch.setattr(cm, "LogMonitor", Mock())
    monkeypatch.setattr(cm, "create_launcher", Mock())
    m = cm.DistributedJobManager(
        dict(
            job_name="train",
            slots_per_node=1,
            required_nodes_num=2,
            cluster_schedule="local",
        ),
        str(tmp_path),
    )
    m._init_components()
    m.ctx.run_state = RunState.RUNNING
    proxy = m.ctx.node_pool_proxy
    pool = proxy._node_pool
    assert isinstance(pool, node_pool.NodePool)
    pool.apply_node_list_resources(["a", "b"], 1)
    assert proxy.backup_nodes() == ["c"]
    site = Site(["a", "b"], ["a", "b", "c"], ["b", "c"], ["a"])
    monkeypatch.setattr(proxy.detector, "run_nhc", site.run_nhc)
    for rank in [0, 1]:
        write(m, rank, "process_start")
    update(m, 1)
    checkpoint(m)
    write(m, 0, "process_exit", code=3)
    p, _ = tick(m)
    assert p["action"] == "REPLACE" and p["target"] == ["c", "b"]
    assert pool.running_nodes == ["a", "b"] and proxy.backup_nodes() == ["c"]
    assert proxy.abnormal_nodes() == [] and site.probes == 1
    # The allocation can change before the local pool is updated.
    site.assigned.remove("c")
    m.slurm_mgr = site
    feed(m, EventType.NHC_MONITOR, type="fault", abnormal_nodes=["a"])
    assert tick(m)[0]["reason"] == "no_authorized_spare"


def test_receipts_written_while_polling_heartbeats(task, monkeypatch):
    update(task, 1)
    tick(task)
    inbox = task.ctx.sop_inbox
    read_lines = inbox.lines
    (inbox.root / "observations").mkdir(exist_ok=True)
    advanced = False

    def advance(path):
        nonlocal advanced
        if path.parent.name == "observations" and not advanced:
            # The writer completes an update just before its heartbeat is read.
            update(task, 2)
            advanced = True
        yield from read_lines(path)

    for rank in (0, 1):
        append(
            inbox.root / "observations" / f"p{rank}.jsonl",
            dict(
                **inbox.binding,
                kind="step_observation",
                source="steps",
                rank=rank,
                instance=f"p{rank}",
                pid=100 + rank,
                iteration=2,
                observed_ns=time.time_ns(),
            ),
        )
    monkeypatch.setattr(inbox, "lines", advance)
    assert tick(task)[0]["action"] == "CONTINUE"
    assert task.ctx.sop_planner.updated == 2
    assert task.ctx.sop_planner.last_coverage["valid"]


def observe(m, rank, **fields):
    row = dict(
        rank=rank,
        instance=f"p{rank}",
        pid=100 + rank,
        kind="step_observation",
        source="steps",
        iteration=1,
        observed_ns=time.time_ns(),
    )
    feed(m, EventType.RECOVERY_EVIDENCE, **(row | fields))


@pytest.mark.parametrize(
    "bad",
    [
        {"iteration": 2},
        {"observed_ns": 1},
        {"observed_ns": 2**63},
        {"pid": 987},
        {"instance": "old"},
        {"kind": "input_gap"},
        {"epoch": 1},
        {"attempt": "old"},
    ],
)
def test_unusable_heartbeat_cannot_infer_stall(task, bad):
    update(task, 1)
    checkpoint(task)
    tick(task)
    feed(task, EventType.LOG_MONITOR, type="hang", cur_iter=1)
    task.ctx.sop_planner.progress_at -= 3600
    observe(task, 0)
    observe(task, 1, **bad)
    assert tick(task)[0]["reason"] == "step_observation_unknown"
    assert task.slurm_mgr.probes == 0
    update(task, 2)
    if bad.get("kind") == "input_gap":
        observe(task, 1, iteration=2)
    assert tick(task)[0]["action"] == "CONTINUE"


@pytest.mark.parametrize("hard", ["exit", "node"])
def test_scope_step_observation_does_not_hide_hard_loss(task, hard):
    update(task, 1)
    checkpoint(task)
    tick(task)
    observe(task, 1, kind="input_gap")
    assert tick(task)[0]["action"] == "WAIT"
    if hard == "exit":
        write(task, 1, "process_exit", code=2)
    else:
        feed(task, EventType.NHC_MONITOR, type="fault", abnormal_nodes=["b"])
    assert tick(task)[0]["action"] == ("RESTART_SAME" if hard == "exit" else "REPLACE")


def test_expired_before_timeout_and_log_ahead(task):
    update(task, 1)
    checkpoint(task)
    tick(task)
    feed(task, EventType.LOG_MONITOR, type="hang", cur_iter=1)
    from adapters.cm import TRAIN_NO_UPDATE_THRESHOLD

    task.ctx.sop_planner.progress_at -= float(TRAIN_NO_UPDATE_THRESHOLD) + 1
    for r in range(2):
        observe(task, r, observed_ns=time.time_ns() - 5_000_000_000)
    assert tick(task)[0]["reason"] == "step_observation_unknown"
    for r in range(2):
        observe(task, r)
    feed(task, EventType.LOG_MONITOR, type="iter", cur_iter=2, skipped_iterations=0)
    assert tick(task)[0]["reason"] == "step_observation_unknown"
    assert task.ctx.sop_planner.last_coverage["log_ahead"]


def test_writer_failure_needs_new_evidence_to_clear(task):
    update(task, 1)
    tick(task)
    observe(task, 0, kind="input_gap", observed_ns=1)
    assert tick(task)[0]["reason"] == "step_observation_unknown"
    observe(task, 0, iteration=2)
    assert tick(task)[0]["reason"] == "step_observation_unknown"
    update(task, 2)
    assert tick(task)[0]["action"] == "CONTINUE"
