"""A QP error is an observation, not a switch command or proof of delivery."""

from dataclasses import asdict
import json
from unittest.mock import Mock

import pytest

from adapters.runtime_events import NodeRelay, transport_key
from tests.test_cm import task, update
from tools.replay_cm import append, tick
from tools.replay_benefit import ingest, r, start
from experiments.one_side.boundary import BoundaryHealth


def readback(**changes):
    row = dict(
        event="qp_readback",
        id=71,
        rank=1,
        peer=0,
        pid=101,
        tx=1,
        status=6,
        seq=12,
        posted=12,
        completed=12,
        lane=0,
        nic="shca_0",
        port=1,
        primary=0,
        paths=4,
        lids=[10, 11, 12, 13],
        primary_lid=10,
        backup_lid=11,
        hca_bytes=[4096, 0, 0, 0],
        primary_bytes=4096,
        backup_bytes=0,
    )
    return {**row, **changes}


def test_job_observes_error_before_any_switch(task, tmp_path):
    update(task, 1)
    tick(task)
    planner = task.ctx.sop_planner
    signals = task.ctx.sop_inbox.runtime_events
    log = tmp_path / "transport-1.jsonl"
    # The injector and the independent readback may both log the failure.
    append(log, readback(mono=1))
    append(log, readback(mono=2))
    tick(task)
    (fault,) = planner.runtime_updates
    assert (fault.symptom, fault.domain, fault.ranks) == ("transport_error", "DP", (1,))
    assert fault.version == fault.common_update == 1
    assert fault.step is None and not fault.hardware
    assert not {"action", "decision", "grant"}.intersection(asdict(fault))

    # A switch, even with observations from both peers, proves no delivery.
    switch = readback(event="boundary_switch", lane=1)
    assert transport_key(switch) == transport_key(readback()) == ("transport", 71, 13)
    append(log, switch)
    append(tmp_path / "transport-0.jsonl", dict(switch, rank=0, peer=1, pid=100, status=3))
    tick(task)
    assert not planner.runtime_updates
    assert not signals.items[transport_key(switch)]["delivered"]

    # Only the transport verifier can confirm a new transfer for that incident.
    signals.repairs(dict(transport="unconfirmed"))
    assert not signals.take()
    signals.repairs(
        dict(
            transport="frames_repaired",
            repairs=[dict(connection=71, sequence=13, dp=[0, 1], step=2)],
        )
    )
    (proof,) = signals.take()
    assert proof.event_id == fault.event_id and proof.version == 2
    assert (proof.symptom, proof.step, proof.common_update) == ("transfer_confirmed", 2, 1)
    signals.transport(readback())
    assert not signals.take()


@pytest.mark.parametrize("event", ["qp_readback", "boundary_switch"])
def test_healthy_peer_does_not_trigger_hardware_sampling(tmp_path, event):
    relay = NodeRelay(tmp_path, "train")
    relay.probe = Mock()
    relay.observe(dict(kind="process_start", rank=1, pid=101, instance="p1", attempt="a", epoch=0))
    for status in (3, 6.0, None):
        relay.observe(readback(event=event, status=status))
    relay.probe.report.assert_not_called()
    relay.observe(readback(event=event))
    relay.probe.report.assert_called_once_with(tmp_path, relay.starts[1], ("transport", 71, 13))


def test_ignore_unbound_or_malformed_readback(task):
    tick(task)
    signals = task.ctx.sop_inbox.runtime_events
    for invalid in (
        dict(pid=102),
        dict(peer=9),
        dict(rank=True),
        dict(id=None),
        dict(completed=-1),
        dict(status=3),
        dict(status="6"),
    ):
        signals.transport(readback(**invalid))
    assert not signals.take()
    signals.transport(readback(event="boundary_switch", lane=1))
    (fault,) = signals.take()
    signals.transport(readback(nic=None, port=None))
    assert not signals.take()
    assert signals.items[transport_key(readback())]["endpoints"]["1"]["nic"] == "shca_0"
    signals.transport(readback(completed=13, posted=13, seq=13))
    (other,) = signals.take()
    assert other.event_id != fault.event_id


def test_archived_readback_before_execution_and_delivery(tmp_path):
    source = r.OUTPUT / "CCLD-StreamHybrid/runs/confirm/result/node-0/auto1"
    if not (source / "transport-0.jsonl").exists():
        pytest.skip("requires the external mixed-parallel transport trace")
    job = start(source, tmp_path)
    planner = job.ctx.sop_planner
    planner.inbox._transport_health = BoundaryHealth()
    ingest(job, source, -1, 40)
    # The trace puts readback and switch on the same sequence. Withhold
    # the latter from the inbox to exercise a real pre-execution poll.
    switches = []
    for path in tmp_path.glob("transport-*.jsonl"):
        rows = r.lines(path)
        with path.open("w") as out:
            for row in rows:
                if row["event"] == "boundary_switch":
                    switches.append((path, row))
                else:
                    print(json.dumps(row), file=out)
    tick(job)
    faults = planner.runtime_updates
    assert len(switches) == 8 and len(faults) == 4
    assert {e.ranks for e in faults} == {(8,), (12,)}
    assert all(e.symptom == "transport_error" and e.common_update == 40 for e in faults)
    observer = planner.inbox._transport_health
    observer.expect_reroute([[8, 0], [12, 4]], 40, "test-authorization")
    assert observer.assess(planner.view)["transport"] == "unconfirmed"
    for path, row in switches:
        append(path, row)
    tick(job)
    assert not planner.runtime_updates
    ingest(job, source, 40, 41)
    tick(job)
    delivered = planner.runtime_updates
    assert len(delivered) == 4
    assert observer.assess(planner.view)["reroute_request"] == "test-authorization"
    assert {e.event_id for e in faults} == {e.event_id for e in delivered}
    assert all(e.symptom == "transfer_confirmed" and e.version == 2 for e in delivered)
