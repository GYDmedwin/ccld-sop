"""Runtime anomaly interface exercises the real collectors, inbox and job consumer."""

from dataclasses import asdict, FrozenInstanceError
import time

import pytest

from tests.test_cm import task, feed, update, write
from tools.replay_cm import EventType, append, lines, tick
from tools.replay_runtime import replay, sources
from adapters.hardware import HostProbe
from adapters.runtime_events import NodeRelay


def records(task):
    return task.ctx.sop_planner.runtime_updates


def comm(task, kind="H1", op=23, **values):
    payload = dict(
        kind=kind,
        comm_hash="c",
        op_count=op,
        rank_mapping_status="verified",
        parallel_domain="DP",
        domain_source="member_layout",
        comm_members=[0, 1],
        global_roots=[1],
        provisional=True,
        watch_time_ns=time.time_ns(),
    )
    feed(task, EventType.RECOVERY_EVIDENCE, **dict(payload, **values))


def test_no_extra_traffic_on_success_or_planned_shutdown(task):
    for step in range(1, 8):
        update(task, step)
    tick(task)
    comm(task, kind="detected", global_roots=[], category="slow")
    write(task, 1, "process_exit", planned=True, code=-15)
    tick(task)
    assert not records(task)
    assert not list(task.ctx.sop_inbox.root.glob("runtime-*.json*"))


def test_job_reads_operation_not_action(task):
    update(task, 1)
    tick(task)
    comm(task)
    tick(task)
    inbox = task.ctx.sop_inbox
    (row,) = records(task)
    assert row.symptom == "wait" and row.ranks == (1,) and row.domain == "DP"
    assert row.common_update == 1 and row.step is None and not row.hardware
    assert "action" not in asdict(row) and "decision" not in asdict(row)
    with pytest.raises(FrozenInstanceError):
        row.step = 23
    assert not inbox.take_anomalies()
    first = row
    comm(task)
    comm(task, op=24, epoch=2)
    comm(task, op=25, attempt="old")
    comm(task, op=26, job="old")
    tick(task)
    assert not records(task)
    comm(task, kind="resolved")
    comm(task)
    tick(task)
    (row,) = records(task)
    assert row.symptom == "wait_cleared" and row.event_id == first.event_id
    assert row.common_update == 1 and row.version == 2
    update(task, 2)
    tick(task)
    assert not records(task) and not inbox.view.alerts


def test_unverified_domain_never_marks_hardware(task):
    tick(task)
    comm(task, parallel_domain="TP")
    comm(task, op=2, rank_mapping_status="unverified")
    tick(task)
    assert len(records(task)) == 2
    for row in records(task):
        assert row.domain == "unknown" and not row.ranks and not row.hardware


def test_distinct_entry_and_collective_completion(task):
    tick(task)
    pair = dict(
        category="entry_timing",
        api="AllReduce",
        first_mono_ns=200,
        late_mono_ns=None,
        pair_ordinal=17,
        send_local=None,
        entry_gap_ms=None,
        evidence_scope="same_host_pair",
    )
    comm(task, "entry_wait", **pair)
    comm(task)
    comm(task, "entry_joined", **dict(pair, late_mono_ns=210))
    comm(task, "entry_wait", **pair)
    tick(task)
    (row,) = records(task)
    assert row.symptom == "wait"
    assert not task.ctx.sop_inbox.view.pair_waits
    assert row.step is None  # distinct host clocks
    comm(task, "resolved")
    tick(task)
    assert records(task)[0].symptom == "wait_cleared"


def test_native_pairs_use_direction_and_ordinal_across_endpoint_renumbering(task):
    # Both resolved records can carry the same sender-local operation number.
    for step in range(1, 11):
        update(task, step)
    assert tick(task)[0]["action"] == "CONTINUE"
    forward = dict(group="native_p2p", send_local=0, recv_local=1, pair_ordinal=22)
    reverse = dict(group="native_p2p", send_local=1, recv_local=0, pair_ordinal=21)
    comm(task, op=42, **forward)
    tick(task)
    (left,) = records(task)
    comm(task, op=43, **reverse)
    tick(task)
    (right,) = records(task)
    assert left.event_id != right.event_id
    update(task, 11)
    assert tick(task)[0]["action"] == "WAIT"  # Progress alone cannot prove completion.
    comm(task, op=43, **reverse)  # A duplicate cannot restart the progress check.
    comm(task, "resolved", op=42, **reverse)
    assert tick(task)[0]["action"] == "WAIT"
    (row,) = records(task)
    assert row.symptom == "wait_cleared" and row.event_id == right.event_id
    comm(task, "resolved", op=42, **forward)
    comm(task, op=43, observed_after_completion=True, **forward)
    assert tick(task)[0]["action"] == "CONTINUE"
    (row,) = records(task)
    assert row.symptom == "wait_cleared" and row.event_id == left.event_id
    assert not task.ctx.sop_inbox.view.alerts


def test_native_entry_and_operation_must_both_finish(task):
    tick(task)
    pair = dict(
        category="entry_timing",
        api="P2P",
        first_mono_ns=200,
        late_mono_ns=None,
        pair_ordinal=12,
        send_local=1,
        entry_gap_ms=None,
        evidence_scope="same_host_pair",
    )
    native = dict(group="native_p2p", send_local=1, recv_local=0, pair_ordinal=12)
    comm(task, "entry_wait", op=21, **pair)
    comm(task, op=22, global_roots=[], **native)
    tick(task)
    (row,) = records(task)
    assert row.symptom == "wait" and row.ranks == (1,)
    comm(task, "entry_joined", op=21, **dict(pair, late_mono_ns=220))
    comm(task, "resolved", op=22, **dict(native, pair_ordinal=13))
    comm(task, "resolved", op=22, **dict(native, pair_ordinal=None))
    tick(task)
    assert not records(task)
    assert len(task.ctx.sop_inbox.view.alerts) == 1
    comm(task, "resolved", op=21, **native)
    tick(task)
    (clear,) = records(task)
    assert clear.symptom == "wait_cleared" and clear.event_id == row.event_id


def test_completed_attribution_cannot_start_an_alarm(task):
    update(task, 1)
    tick(task)
    comm(task, observed_after_completion=True)
    assert tick(task)[0]["action"] == "CONTINUE"
    assert not records(task) and not task.ctx.sop_inbox.view.alerts


def test_cleanup_gap_preserves_independent_exit(task):
    update(task, 1)
    assert tick(task)[0]["action"] == "CONTINUE"
    write(task, 1, "process_exit", code=-9)
    assert tick(task)[0]["reason"] == "no_recovery_point"
    (exited,) = records(task)
    comm(task, "undetermined", category="coverage_gap", watch_time_ns=999)
    plan = tick(task)[0]
    assert (plan["action"], plan["reason"]) == ("WAIT", "observation_gap")
    (gap,) = records(task)
    assert gap.symptom == "input_gap" and gap.observed_ns == 999
    assert gap.event_id != exited.event_id
    assert task.ctx.sop_inbox.view.status()["assessment"] == "EXIT_NO_RECOVERY_POINT"
    assert task.ctx.sop_inbox.view.exits[1]["code"] == -9


def test_exit_before_registration_and_late_step(task):
    inbox = task.ctx.sop_inbox
    feed(
        task,
        EventType.RECOVERY_EVIDENCE,
        kind="process_exit",
        instance="p1",
        rank=1,
        pid=101,
        code=-9,
        observed_ns=500,
    )
    comm(task)
    update(task, 1)
    write(task, 0, "step_end", iteration=2, consumed_samples=8, skipped=False)
    tick(task)
    assert len(records(task)) == 2
    (exited,) = [r for r in records(task) if r.symptom == "process_exit"]
    assert exited.exit_code == -9 and exited.ranks == (1,) and exited.common_update == 1
    assert all(not e.hardware for e in records(task))
    assert inbox.view.steps.status()["pending"]["missing"] == [1]


def test_sensor_delta_and_release(tmp_path):
    files = {
        "devices/system/edac/mc/mc0/ue_count": "9",
        "class/drm/card2/device/ras/umc_err_count": "ue: 3\nce: 5\n",
        "class/infiniband/shca_0/ports/1/state": "4: ACTIVE",
        "class/infiniband/shca_0/ports/1/counters/link_downed": "12",
    }
    paths = [tmp_path / p for p in files]
    for p, value in zip(paths, files.values()):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(value)
    probe = HostProbe(tmp_path)
    assert not probe.sample()["findings"]  # historical counts do not incriminate this execution
    for p, val in zip(paths, ["10", "ue: 4\nce: 6", "4: ACTIVE", "13"]):
        p.write_text(val)
    probe.begin_batch()
    sample = probe.sample()
    assert {f["source"] for f in sample["findings"]} == {"host", "gpu", "rdma"}
    assert all(f["value"] - f["before"] == 1 for f in sample["findings"])
    paths[0].write_text("0")
    paths[1].unlink()
    paths[2].write_text("1: DOWN")
    paths[3].unlink()
    probe.begin_batch()
    sample = probe.sample()
    assert sample["coverage"] == dict(host="unknown", gpu="unknown", rdma="partial")
    assert [f["value"] for f in sample["findings"]] == ["1: DOWN"]


def rdma_event(**changes):
    return dict(
        dict(
            event="port_error",
            id=81,
            rank=1,
            peer=0,
            instance="p1",
            pid=101,
            nic="shca_0",
            port=1,
            qp=0,
            code=10,
            vendor_err=0,
            observed_ns=time.time_ns(),
        ),
        **changes,
    )


def test_late_remote_evidence_cannot_change_plan(task, tmp_path):
    inbox = task.ctx.sop_inbox
    update(task, 1)
    plan, _ = tick(task)
    remote = NodeRelay(tmp_path, "train")
    port = tmp_path / "sys/class/infiniband/shca_0/ports/1/state"
    port.parent.mkdir(parents=True)
    port.write_text("4: ACTIVE")
    remote.probe = HostProbe(tmp_path / "sys")
    remote.probe.host = "b"
    remote.observe(
        dict(inbox.binding, kind="process_start", pid=101, instance="p1", host="b", rank=1)
    )
    row = rdma_event(event="qp_error", qp=51)
    append(tmp_path / "rdma-1.jsonl", row)
    assert tick(task) == (plan, "NONE")
    (first,) = records(task)
    assert first.symptom == "qp_error" and not first.hardware
    port.write_text("1: DOWN")
    remote.observe(row)
    assert tick(task) == (plan, "NONE")
    (second,) = records(task)
    assert second.event_id == first.event_id and second.version == first.version + 1
    (evidence,) = second.hardware
    assert evidence.kind == "port_down" and evidence.host == "b" and evidence.device == "shca_0:1"
    assert "coverage" not in str(asdict(second)) and "sys/" not in str(asdict(second))
    assert not task.slurm_mgr.probes
    f = tmp_path / "hardware/p1.jsonl"
    (sample,) = lines(f)
    for bad in (
        dict(attempt="previous"),
        dict(epoch=2),
        dict(job="another"),
        dict(pid=200),
        dict(host="a"),
        dict(instance="new"),
        dict(observed_ns=1),
    ):
        append(f, {**sample, "findings": [], "observed_ns": time.time_ns(), **bad})
    append(tmp_path / "rdma-1.jsonl", rdma_event(instance="stale"))
    append(tmp_path / "rdma-1.jsonl", rdma_event(pid=555))
    assert tick(task) == (plan, "NONE")
    assert not records(task)
    down = rdma_event()
    append(tmp_path / "rdma-1.jsonl", down)
    tick(task)
    (port,) = records(task)
    assert port.hardware[0].kind == "port_error"
    # The relay samples DOWN before the recovery but its message arrives last.
    remote.root = tmp_path / "remote"
    remote.root.mkdir()
    remote.probe.begin_batch()
    remote.observe(down)
    (pending,) = lines(remote.root / "hardware/p1.jsonl")
    assert pending["findings"][0]["value"] == "1: DOWN"
    append(tmp_path / "rdma-1.jsonl", rdma_event(event="port_active", code=9))
    tick(task)
    (cleared,) = records(task)
    assert cleared.event_id == port.event_id and cleared.symptom == "port_active"
    assert not cleared.hardware
    update(task, 2)
    append(f, pending)
    tick(task)
    assert not records(task)


def test_log_exit_alone_is_not_process_exit(task):
    tick(task)
    feed(task, EventType.LOG_MONITOR, type="exit", cur_iter=41)
    tick(task)
    (row,) = records(task)
    assert row.symptom == "log_exit" and row.exit_code is None
    assert row.step is None and row.common_update is None


@pytest.mark.parametrize("source", list(sources()), ids=lambda d: d.name)
def test_archived_runtime_inputs(source):
    events = replay(source)
    assert all(not e.hardware for e in events)
    name = source.name
    if name.startswith("control"):
        assert not events
    elif name.startswith(("slow", "hang", "crash")):
        kind, axis = name.split("-")
        assert any(e.domain == axis[:2].upper() and e.step == 11 for e in events)
        if kind == "hang":
            assert any(e.symptom == "wait_cleared" for e in events)
            assert not any(e.symptom == "wait" for e in events)
        if kind == "crash":
            first = min(
                (e for e in events if e.symptom == "process_exit"), key=lambda e: e.observed_ns
            )
            assert first.ranks == (int(axis[-1]),)
        assert all(e.common_update is None for e in events)
    elif name == "interrupted":
        (event,) = events
        assert event.ranks == (3,) and event.symptom == "process_exit"
        assert event.common_update == 10
        assert "missing" not in asdict(event)
    elif name == "auto1":
        assert len(events) == 4
        assert all(e.symptom == "transfer_confirmed" and e.step == 41 for e in events)


@pytest.mark.parametrize("matches", [True, False], ids=["bound-gpu", "another-gpu"])
def test_gpu_hardware_requires_matching_pci_identity(task, tmp_path, matches):
    update(task, 1)
    tick(task)
    root = tmp_path / "sys"
    gpu = root / "devices/0000:03:00.0"
    ras = gpu / "ras/umc_err_count"
    ras.parent.mkdir(parents=True)
    ras.write_text("ue: 2\nce: 0\n")
    drm = root / "class/drm/card1/device"
    drm.parent.mkdir(parents=True)
    drm.symlink_to(gpu)
    # Ordinals in the job are intentionally different from DRM's card number.
    append(
        tmp_path / "worker-1.jsonl",
        dict(
            event="layout",
            rank=1,
            pid=101,
            instance="p1",
            gpu_pci="0000:03:00.0" if matches else "0000:04:00.0",
            device=5,
        ),
    )
    sensor = HostProbe(root)
    sensor.host = "b"
    task.ctx.sop_inbox.runtime_events.probe = sensor
    ras.write_text("ue: 3\nce: 1\n")
    comm(task)
    tick(task)
    (event,) = records(task)
    assert bool(event.hardware) == matches
    if matches:
        (evidence,) = event.hardware
        assert evidence.device == "0000:03:00.0" and evidence.kind == "gpu_ue"
        assert evidence.since_ns < evidence.observed_ns
        assert "umc_err_count" not in str(asdict(event))
    assert not task.slurm_mgr.probes


def test_rdma_ignores_unrelated_device_on_same_host(task, tmp_path):
    update(task, 1)
    tick(task)
    root = tmp_path / "sys"
    for number in range(2):
        port = root / f"class/infiniband/shca_{number}/ports/1/state"
        port.parent.mkdir(parents=True)
        port.write_text("4: ACTIVE")
    sensor = HostProbe(root)
    sensor.host = "b"
    task.ctx.sop_inbox.runtime_events.probe = sensor
    port.write_text("1: DOWN")  # shca_1 is down, this connection uses shca_0
    append(tmp_path / "rdma-1.jsonl", rdma_event(event="wc_error", qp=77))
    tick(task)
    (event,) = records(task)
    assert event.symptom == "wc_error" and not event.hardware
    assert not task.slurm_mgr.probes


def test_port_recovery_does_not_reuse_a_previous_down_sample(task, tmp_path):
    update(task, 1)
    tick(task)
    root = tmp_path / "sys"
    state = root / "class/infiniband/shca_0/ports/1/state"
    state.parent.mkdir(parents=True)
    state.write_text("4: ACTIVE")
    sensor = HostProbe(root)
    sensor.host = "b"
    task.ctx.sop_inbox.runtime_events.probe = sensor
    state.write_text("1: DOWN")
    append(tmp_path / "rdma-1.jsonl", rdma_event())
    tick(task)
    (down,) = records(task)
    assert {e.kind for e in down.hardware} == {"port_down", "port_error"}

    state.write_text("4: ACTIVE")
    append(tmp_path / "rdma-1.jsonl", rdma_event(event="port_active", code=9))
    tick(task)
    (up,) = records(task)
    assert up.event_id == down.event_id and up.version == down.version + 1
    assert up.symptom == "port_active" and not up.hardware

    # Another driver alert can arrive while the local port reads as active.
    append(tmp_path / "rdma-1.jsonl", rdma_event())
    tick(task)
    (again,) = records(task)
    assert again.event_id == up.event_id and again.version == up.version + 1
    assert [e.kind for e in again.hardware] == ["port_error"]


def test_missing_step_writer_is_not_a_crash(task, tmp_path):
    update(task, 1)
    tick(task)
    b = task.ctx.sop_inbox
    folder = tmp_path / "observations"
    folder.mkdir()
    gap = dict(
        b.binding,
        source="steps",
        kind="input_gap",
        instance="p1",
        pid=101,
        rank=1,
        iteration=1,
        observed_ns=time.time_ns(),
    )
    append(folder / "p1.jsonl", gap)
    tick(task)
    (event,) = records(task)
    assert event.symptom == "input_gap" and event.ranks == (1,) and not event.hardware
    assert event.exit_code is None and event.common_update == 1


def test_late_cpu_evidence_must_match_generation(task, tmp_path):
    update(task, 1)
    tick(task)
    root = tmp_path / "sys"
    counter = root / "devices/system/edac/mc/mc0/ue_count"
    counter.parent.mkdir(parents=True)
    counter.write_text("5")
    relay = NodeRelay(tmp_path, "train")
    relay.probe = HostProbe(root)
    relay.probe.host = "b"
    start = dict(
        task.ctx.sop_inbox.binding, kind="process_start", rank=1, pid=101, host="b", instance="p1"
    )
    relay.observe(start)
    write(task, 1, "process_exit", code=7, observed_ns=time.time_ns())
    tick(task)
    (exit_event,) = records(task)
    assert not exit_event.hardware
    counter.write_text("6")
    relay.observe(dict(start, kind="process_exit", code=7, planned=False))
    tick(task)
    (revised,) = records(task)
    assert revised.event_id == exit_event.event_id and revised.version == 2
    assert revised.hardware[0].kind == "memory_ue" and revised.hardware[0].device is None
    assert revised.hardware[0].host == "b"


def test_step_inconsistency_once_even_when_receipts_continue(task):
    update(task, 1)
    tick(task)
    for rank in range(2):
        write(task, rank, "step_end", iteration=2, skipped=bool(rank), consumed_samples=8)
    tick(task)
    (event,) = records(task)
    assert event.symptom == "outcome_or_sample_mismatch" and event.common_update == 1
    update(task, 3)
    tick(task)
    assert not records(task)


def test_training_context_can_arrive_late_once(task, tmp_path):
    for f in (tmp_path / "events").glob("*.jsonl"):
        (start,) = lines(f)
        f.write_text("")
        append(f, dict(start, host="a"))
    update(task, 1)
    tick(task)
    comm(
        task,
        "entry_wait",
        category="entry_timing",
        api="AllReduce",
        first_mono_ns=500,
        late_mono_ns=None,
        pair_ordinal=19,
        send_local=None,
        entry_gap_ms=None,
        evidence_scope="same_host_pair",
    )
    tick(task)
    (event,) = records(task)
    assert event.symptom == "wait" and event.step is None and event.common_update == 1
    path = tmp_path / "worker-0.jsonl"
    append(path, dict(event="layout", rank=0, pid=100, instance="p0"))
    append(path, dict(event="enter", rank=0, mono=450, axis="dp", members=[0, 1], step=2))
    tick(task)
    (revised,) = records(task)
    assert revised.step == 2 and revised.event_id == event.event_id and revised.version == 2
    update(task, 2)
    tick(task)
    assert not records(task)


def test_same_operation_slowness_cannot_settle_wait(task):
    tick(task)
    comm(task)
    tick(task)
    (event,) = records(task)
    comm(task, "S1", category="slow", provisional=False)
    tick(task)
    assert not records(task)
    comm(task, "resolved")
    tick(task)
    (cleared,) = records(task)
    assert cleared.event_id == event.event_id and cleared.symptom == "wait_cleared"


def test_an_open_wait_survives_short_observations(task):
    tick(task)
    task.ctx.sop_inbox.runtime_events.LIMIT = 2
    comm(task)
    tick(task)
    (pending,) = records(task)
    for i in range(3):
        comm(task, "S1", op=100 + i, category="slow", provisional=False)
        tick(task)
        assert len(records(task)) == 1
    comm(task, "resolved")
    tick(task)
    (closed,) = records(task)
    assert closed.event_id == pending.event_id and closed.symptom == "wait_cleared"


def test_replay_uses_archived_measurements_only(task, tmp_path, monkeypatch):
    update(task, 1)
    tick(task)
    node = NodeRelay(tmp_path, "train")
    port = tmp_path / "sys/class/infiniband/shca_0/ports/1/state"
    port.parent.mkdir(parents=True)
    port.write_text("1: DOWN")
    node.probe = HostProbe(tmp_path / "sys")
    node.probe.host = "b"
    node.observe(
        dict(
            task.ctx.sop_inbox.binding,
            kind="process_start",
            pid=101,
            instance="p1",
            host="b",
            rank=1,
        )
    )
    row = rdma_event(event="wc_error", qp=77)
    append(tmp_path / "rdma-1.jsonl", row)
    node.observe(row)
    monkeypatch.setattr(
        "adapters.runtime.HostProbe", lambda: pytest.fail("live measurement in replay")
    )
    (event,) = replay(tmp_path)
    assert event.hardware[0].device == "shca_0:1" and event.hardware[0].kind == "port_down"
