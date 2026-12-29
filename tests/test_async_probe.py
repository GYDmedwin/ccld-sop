"""Job consumes symptoms immediately and merges device evidence on a later poll."""

from threading import Event, get_ident
import time

import pytest

from adapters.hardware import HostProbe
from tests.test_runtime import rdma_event, task, tick


class SlowProbe(HostProbe):
    """Hold the first device read until the job has handled its urgent work."""

    def __init__(self, root):
        self.port = root / "class/infiniband/shca_0/ports/1/state"
        self.port.parent.mkdir(parents=True)
        self.port.write_text("1: DOWN")
        super().__init__(root)
        self.host = "b"
        self.started = Event()
        self.release = Event()
        self.batches = []
        self.reads = []

    def begin_batch(self):
        self.batches.append(get_ident())
        super().begin_batch()

    def sample(self):
        self.started.set()
        assert self.release.wait(3), "job blocked on a device read"
        sample = super().sample()
        self.reads.append(get_ident())
        return sample


@pytest.fixture
def signals(task, tmp_path):
    tick(task)
    events = task.ctx.sop_inbox.runtime_events
    events.probe = SlowProbe(tmp_path / "sys")
    return events


def poll(signals, *qps):
    signals.begin_batch()
    for qp in qps:
        signals.rdma(rdma_event(event="wc_error", qp=qp))
    return signals.take()


def test_slow_read_does_not_delay_job_and_one_sample_updates_both_keys(signals):
    probe = signals.probe
    with signals.background_probe():
        try:
            first = poll(signals, 10, 11)
            assert probe.started.wait(2)
            assert len(first) == 2 and len({e.event_id for e in first}) == 2
            assert all(e.symptom == "wc_error" and e.version == 1 and not e.hardware for e in first)
            assert not poll(signals)
            assert not probe.reads
        finally:
            probe.release.set()

        deadline = time.monotonic() + 3
        while not (revised := poll(signals)):
            assert time.monotonic() < deadline, "late evidence was not delivered"
            time.sleep(0.001)
        assert len(revised) == 2
        assert {e.event_id for e in revised} == {e.event_id for e in first}
        for event in revised:
            assert event.version == 2
            (evidence,) = event.hardware
            assert evidence.device == "shca_0:1" and evidence.kind == "port_down"
        assert not poll(signals)
    assert len(probe.reads) == 1
    assert set(probe.batches) == set(probe.reads) and get_ident() not in probe.batches


def test_superseded_read_cannot_revise_newer_incident(signals, monkeypatch):
    probe = signals.probe
    sample = probe.sample

    def recover_after_read():
        result = sample()
        probe.port.write_text("4: ACTIVE")
        return result

    monkeypatch.setattr(probe, "sample", recover_after_read)
    with signals.background_probe():
        try:
            (first,) = poll(signals, 10)
            assert probe.started.wait(2)
            (latest,) = poll(signals, 10)
            assert latest.event_id == first.event_id and latest.version == 2
            assert not latest.hardware
            # The first sample completes *after* the new WC. Its timestamp
            # alone cannot tell which request it belongs to.
        finally:
            probe.release.set()
        deadline = time.monotonic() + 3
        while len(probe.reads) < 2:
            assert not poll(signals), "stale port failure crossed incident revisions"
            assert time.monotonic() < deadline, "newer incident was not sampled"
            time.sleep(0.001)
    assert len(probe.reads) == 2
    assert not signals.take()


def test_exit_drains_active_and_pending_without_replaying_heartbeats(signals):
    probe = signals.probe
    with signals.background_probe():
        try:
            (first,) = poll(signals, 10)
            assert probe.started.wait(2)
            for _ in range(10):
                assert not poll(signals)
            (second,) = poll(signals, 11)
            assert second.event_id != first.event_id and not probe.reads
        finally:
            probe.release.set()
    assert len(probe.batches) == len(probe.reads) == 2
    revised = signals.take()
    assert {e.event_id for e in revised} == {first.event_id, second.event_id}
    assert all(e.version == 2 and e.hardware[0].kind == "port_down" for e in revised)
    assert not signals.take()


def test_read_failure_reports_a_gap_and_does_not_disable_later_reads(signals, monkeypatch):
    probe = signals.probe
    read = probe.sample
    attempts = []

    def fail_once():
        attempts.append(get_ident())
        if len(attempts) == 1:
            raise OSError("unavailable sensor")
        return read()

    monkeypatch.setattr(probe, "sample", fail_once)
    probe.release.set()
    with signals.background_probe():
        (first,) = poll(signals, 10)
        assert first.symptom == "wc_error" and not first.hardware
        deadline = time.monotonic() + 3
        while not (events := poll(signals)):
            assert time.monotonic() < deadline
            time.sleep(0.001)
        (gap,) = events
        assert gap.symptom == "observation_gap" and not gap.hardware
        assert not poll(signals)
        (second,) = poll(signals, 11)
        assert second.event_id != first.event_id
        while not (events := poll(signals)):
            assert time.monotonic() < deadline
            time.sleep(0.001)
        (revised,) = events
        assert revised.event_id == second.event_id and revised.hardware[0].kind == "port_down"
    assert len(attempts) == 2 and attempts[0] == attempts[1] != get_ident()
