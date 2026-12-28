"""Local records, event-scoped analysis and the public Runtime -> Job contract."""

from dataclasses import asdict
from unittest.mock import patch
import time

import pytest

from adapters.hardware import HostProbe, finding_kind
from adapters.runtime_events import NodeRelay
from tools.replay_cm import lines
from experiments.runtime_job.sensor_fixture import SENSOR_ARMS, fixture, history, trial
from tests.test_runtime import append, comm, rdma_event, records, task, tick, update, write


PCI = "0000:55:00.0"
OTHER = "0000:b5:00.0"


def attach(task, root, probe, gpu=PCI):
    probe.host = "b"
    task.ctx.sop_inbox.runtime_events.probe = probe
    append(
        root / "worker-1.jsonl",
        dict(event="layout", rank=1, pid=101, instance="p1", gpu_pci=gpu, device=5),
    )


@pytest.mark.parametrize("arm,expected", SENSOR_ARMS.items())
@pytest.mark.parametrize("symptom", ("slow", "wait", "process_exit"))
def test_job_evidence_on_exception_only(task, tmp_path, symptom, arm, expected):
    update(task, 1)
    tick(task)
    probe = trial(tmp_path / "sys", OTHER if arm == "other_hot" else PCI, arm)
    attach(task, tmp_path, probe)
    if symptom == "process_exit":
        write(task, 1, "process_exit", planned=False, code=-9, observed_ns=time.time_ns())
    else:
        comm(task, kind="S1" if symptom == "slow" else "H1", provisional=False)
    tick(task)
    (event,) = records(task)
    assert event.symptom == symptom and event.ranks == (1,)
    # The existing restart path checks resources once, with or without hardware evidence.
    assert task.slurm_mgr.probes == int(symptom == "process_exit")
    if not expected:
        assert not event.hardware
        return
    (evidence,) = event.hardware
    assert evidence.kind == expected and evidence.host == "b" and evidence.device == PCI
    assert set(asdict(evidence)) == {"kind", "device", "host", "observed_ns", "since_ns"}
    assert (evidence.since_ns is not None) == expected.endswith("_throttle")
    if arm == "prior_hot":
        assert evidence.observed_ns == probe.sensors.frames[-1][0]
        assert evidence.observed_ns < probe.cached["observed_ns"]
        assert evidence.observed_ns < event.observed_ns


def test_recording_does_not_trigger_analysis_or_messages(task, tmp_path, monkeypatch):
    update(task, 1)
    tick(task)
    root = tmp_path / "sys"
    _, folder = fixture(root, PCI)
    monkeypatch.setenv("INTERVAL_MONITOR", "1")
    probe = HostProbe(root)
    attach(task, tmp_path, probe)
    with patch("adapters.telemetry._hwmon", side_effect=AssertionError("early analysis")), patch(
        "adapters.telemetry._limits", side_effect=AssertionError("early counter parsing")
    ):
        for step in range(2, 11):
            probe.sensors.last_record -= 1
            (folder / "temp1_input").write_text(str(102000 + step))
            update(task, step)
            tick(task)
            assert probe.cached is None and not records(task)
        assert len(probe.sensors.frames) == 3
        assert b"102010" in probe.sensors.frames[-1][1].values()
        assert not list((tmp_path / "hardware").glob("*"))
    (folder / "temp1_input").write_text("50000")
    comm(task)
    comm(task, op=24)
    with patch.object(probe.sensors, "sample", wraps=probe.sensors.sample) as analysis:
        tick(task)
        assert analysis.call_count == 1
    assert len(records(task)) == 2
    assert all(e.hardware[0].kind == "temperature_high" for e in records(task))
    assert all(e.hardware[0].observed_ns == probe.sensors.frames[-1][0] for e in records(task))


def test_expired_history_and_prior_instance_cannot_be_attached(task, tmp_path, monkeypatch):
    monkeypatch.setenv("INTERVAL_MONITOR", "1")
    probe = trial(tmp_path / "sys", PCI, "prior_hot")
    with patch("time.time_ns", return_value=time.time_ns() + 3_000_000_000):
        assert not probe.sample()["findings"]
    probe.begin_batch()
    attach(task, tmp_path, probe)
    update(task, 1)
    tick(task)
    task.ctx.sop_inbox.runtime_events.starts[1] = time.time_ns()
    comm(task)
    tick(task)
    assert not records(task)[0].hardware


@pytest.mark.parametrize(
    "attr,val",
    (
        ("temp1_fault", "1"),
        ("temp1_fault", "unknown"),
        ("temp1_enable", "0"),
        ("temp1_crit", "0"),
        ("temp1_crit", "N/A"),
        ("temp1_crit", "-1"),
        ("temp1_input", "invalid"),
        ("temp1_input", "99999"),
    ),
)
def test_invalid_sensors_are_unknown(tmp_path, attr, val):
    root = tmp_path / "sys"
    _, folder = fixture(root, PCI)
    probe = HostProbe(root)
    (folder / "temp1_input").write_text("105000")
    (folder / attr).write_text(val)
    assert not probe.sample()["findings"]


def test_counter_reset_and_unsupported_read_do_not_show_throttling(tmp_path):
    root = tmp_path / "sys"
    gpu, _ = fixture(root, PCI)
    probe = HostProbe(root)
    for val in (history(0, 0), "n/a", history(0, 0, 2000)):
        (gpu / "pp_gfx_limit_info").write_text(val)
        probe.sensors.last_record -= probe.sensors.interval
        probe.begin_batch()
        assert not probe.sample()["findings"]


def test_different_active_cap_and_sampling_deduplication(tmp_path):
    root = tmp_path / "sys"
    _, folder = fixture(root, PCI)
    (folder / "temp2_input").write_text("55000")
    (folder / "temp2_crit").write_text("100000")
    probe = HostProbe(root)
    for number in (1, 2):
        (folder / f"temp{number}_input").write_text("101000")
    (folder / "power1_cap").write_text("60000000")
    assert sorted(finding_kind(i) for i in probe.sample()["findings"]) == [
        "power_limit",
        "temperature_high",
    ]


@pytest.mark.parametrize(
    "mode", ("driver_only", "bus_only", "hidden_bus", "rebound", "absent_at_launch")
)
def test_missing_requires_both_registrations_and_a_valid_baseline(tmp_path, mode):
    root = tmp_path / "sys"
    gpu, _ = fixture(root, PCI)
    device = root / "class/drm/card0/device"
    bus = root / "bus/pci/devices"
    if mode == "absent_at_launch":
        (bus / PCI).unlink()
    probe = HostProbe(root)
    if mode != "bus_only":
        device.unlink()
    if mode not in ("driver_only", "absent_at_launch"):
        (bus / PCI).unlink()
    if mode == "hidden_bus":
        (bus / "0000:00:01.0").rmdir()
    if mode == "rebound":
        other = gpu.parent / OTHER
        (other / "ras").mkdir(parents=True)
        (other / "ras/umc_err_count").write_text("ue: 50")
        device.symlink_to(other)
    assert not probe.sample()["findings"]


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("alarm", "temperature_alarm"),
        ("power", "power_limit"),
        ("gone", "device_missing"),
        ("other", None),
        ("unbound", None),
    ],
)
def test_rdma_hwmon_and_device_loss_follow_the_actual_endpoint(task, tmp_path, mode, expected):
    update(task, 1)
    tick(task)
    root = tmp_path / "sys"
    nic = root / "class/infiniband/shca_0"
    port = nic / "ports/1"
    port.mkdir(parents=True)
    (port / "state").write_text("4: ACTIVE")
    pci = root / "bus/pci/devices" / PCI
    folder = pci / "hwmon/hwmon5"
    folder.mkdir(parents=True)
    (pci.parent / OTHER).mkdir()
    (nic / "device").symlink_to(pci)
    (folder / "temp1_crit_alarm").write_text("0")
    (folder / "power1_input").write_text("42")
    (folder / "power1_max").write_text("50")
    probe = HostProbe(root)
    attach(task, tmp_path, probe)
    if mode == "gone":
        (nic / "device").unlink()
        pci.rename(root / "removed")
    elif mode == "power":
        (folder / "power1_input").write_text("70")
    else:
        (folder / "temp1_crit_alarm").write_text("1")
    if mode == "unbound":
        comm(task)
    else:
        nic = "shca_1" if mode == "other" else "shca_0"
        append(tmp_path / "rdma-1.jsonl", rdma_event(event="wc_error", nic=nic))
    tick(task)
    (event,) = records(task)
    if expected:
        (evidence,) = event.hardware
        assert evidence.kind == expected and evidence.device == "shca_0:1"
    else:
        assert not event.hardware


def test_cpu_host_needs_a_device_limit(task, tmp_path):
    root = tmp_path / "sys"
    sensor = root / "class/hwmon/hwmon0"
    sensor.mkdir(parents=True)
    (sensor / "name").write_text("k10temp")
    (sensor / "temp1_input").write_text("106000")
    assert not HostProbe(root).sample()["findings"]
    (sensor / "temp1_crit").write_text("105000")
    attach(task, tmp_path, HostProbe(root))
    update(task, 1)
    tick(task)
    comm(task)
    tick(task)
    (evidence,) = records(task)[0].hardware
    assert evidence.kind == "temperature_high" and evidence.device is None and evidence.host == "b"


def test_reject_unsourced_or_inconsistent_sensor_findings():
    item = dict(
        source="gpu",
        device=PCI,
        path="class/drm/card7/device/hwmon/hwmon0/temp1_input",
        value=105000,
        threshold="crit",
        limit=100000,
    )
    assert finding_kind(item) == "temperature_high"
    for change in (
        dict(value=True),
        dict(value=1),
        dict(threshold="cap_max"),
        dict(limit=0),
        dict(device="GPU5"),
        dict(source="host"),
        dict(path="/sys/" + item["path"]),
        dict(path="class/drm/card7/device/pp_gfx_limit_info", reason="Idle", before=2),
        dict(path="class/drm/card7/device", pci=OTHER, before=True, value=False),
    ):
        assert not finding_kind(dict(item, **change))


def test_only_channels_with_evidence_are_retained(tmp_path):
    root = tmp_path / "sys"
    gpu, folder = fixture(root, PCI)
    (folder / "power2_average").write_text("100")
    (folder / "power2_cap_max").write_text("42")
    (folder / "temp5_input").write_text("30000")
    probe = HostProbe(root)
    names = {p.name for p in probe.sensors.channels}
    assert {
        "power1_cap",
        "power1_average",
        "temp1_crit",
        "temp1_input",
        "pp_gfx_limit_info",
    } <= names
    assert not names.intersection(
        {"power2_average", "power1_cap_max", "power2_cap_max", "temp5_input", "freq1_input"}
    )
    assert all(isinstance(raw, bytes) for raw in probe.sensors.frames[-1][1].values())
    assert not probe.sample()["findings"]


def test_cadence_uses_one_recorder_per_monitor_tick(tmp_path, monkeypatch):
    root = tmp_path / "sys"
    fixture(root, PCI)
    monkeypatch.setenv("INTERVAL_MONITOR", "5")
    with patch("adapters.telemetry.time.monotonic", return_value=101.0) as clock:
        probe = HostProbe(root)
        with patch.object(probe.sensors, "_read", wraps=probe.sensors._read) as read:
            for i in range(100):
                clock.return_value = 101.0 + i / 20.0
                probe.begin_batch()
            assert not read.called and not probe.cached
            clock.return_value = 106
            probe.begin_batch()
            assert read.call_count == 1 and not probe.cached
            # An incident in this same batch can use its fresh recording.
            sample = probe.sample()
            assert probe.sample() is sample and read.call_count == 1


@pytest.mark.parametrize(
    "reason,kind",
    [
        ("HBM", "thermal_throttle"),
        ("VRHot", "thermal_throttle"),
        ("Hotspot", "thermal_throttle"),
        ("PPT", "power_throttle"),
    ],
)
def test_known_limit_reasons_need_a_positive_delta(tmp_path, reason, kind):
    root = tmp_path / "sys"
    device, _ = fixture(root, PCI)
    path = device / "pp_gfx_limit_info"
    path.write_text(f"{reason} Limit: 2\nIdle Limit: 300\n")
    probe = HostProbe(root)
    path.write_text(f"{reason} Limit: 3\nIdle Limit: 400\n")
    (finding,) = probe.sample()["findings"]
    assert finding_kind(finding) == kind
    assert finding["since_ns"] < finding["observed_ns"]


def test_driver_alarm_independent_of_a_power_limit(tmp_path):
    root = tmp_path / "sys"
    _, folder = fixture(root, PCI)
    (folder / "power1_alarm").write_text("0")
    probe = HostProbe(root)
    (folder / "power1_average").write_text("1")
    (folder / "power1_alarm").write_text("1")
    (finding,) = probe.sample()["findings"]
    assert finding_kind(finding) == "power_alarm"


def test_remote_sample_preserves_time_and_ignores_unusable_replies(task, tmp_path):
    update(task, 1)
    tick(task)
    attach(task, tmp_path, HostProbe(tmp_path / "no-local-sensors"))
    task.ctx.sop_inbox.runtime_events.probe.host = "a"
    write(task, 1, "process_exit", planned=False, code=-9, observed_ns=time.time_ns())
    tick(task)
    (event,) = records(task)
    assert not event.hardware
    start, exit_row = lines(tmp_path / "events/p1.jsonl")
    remote = tmp_path / "relay"
    remote.mkdir()
    node = NodeRelay(remote, "train")
    node.probe = trial(remote / "sys", PCI, "thermal")
    node.probe.host = "b"
    node.observe(start)
    node.observe(exit_row)
    (sample,) = lines(remote / "hardware/p1.jsonl")
    (evidence,) = sample["findings"]
    (tmp_path / "hardware").mkdir(exist_ok=True)
    for changes in [
        dict(observed_ns=sample["observed_ns"] + 1),
        dict(since_ns=evidence["observed_ns"] + 1),
        dict(observed_ns=None),
        dict(since_ns=0),
        dict(reason="Idle"),
        dict(value=evidence["before"]),
        dict(value=True),
    ]:
        append(tmp_path / "hardware/p1.jsonl", dict(sample, findings=[dict(evidence, **changes)]))
    tick(task)
    assert not records(task)
    append(tmp_path / "hardware/p1.jsonl", sample)
    tick(task)
    (revision,) = records(task)
    assert (revision.event_id, revision.version) == (event.event_id, 2)
    (finding,) = revision.hardware
    assert finding.kind == "thermal_throttle"
    assert (finding.observed_ns, finding.since_ns) == (
        evidence["observed_ns"],
        evidence["since_ns"],
    )
