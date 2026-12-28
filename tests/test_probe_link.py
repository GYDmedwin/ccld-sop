"""Exercise the reverse sample request and the existing forward evidence path."""

import json
import socket

import pytest

from tests.test_runtime import task, comm, tick, records, update
from tools.replay_cm import append, lines
from adapters.hardware import HostProbe
from adapters.probe_link import ProbeLink
from adapters.runtime_events import NodeRelay
from experiments.runtime_job.replay import gpu_fixture


@pytest.fixture
def relay(task, tmp_path):
    inbox = task.ctx.sop_inbox
    peer = tmp_path / "other"
    peer.mkdir()
    counter = gpu_fixture(peer, "0000:03:00.0")
    node = NodeRelay(peer, "train")
    node.probe = HostProbe(peer)
    node.probe.host = "b"
    node.observe(lines(tmp_path / "events/p1.jsonl")[0])
    update(task, 1)
    tick(task)
    a, b = socket.socketpair()
    with a, b:
        yield ProbeLink(inbox, a), ProbeLink(inbox, b, node), counter


@pytest.mark.parametrize("kind", ["S1", "H1"])
@pytest.mark.parametrize("match", [True, False])
def test_late_remote_sample_revises_only_matching_evidence(task, relay, tmp_path, kind, match):
    primary, remote, counter = relay
    append(
        tmp_path / "worker-1.jsonl",
        dict(
            event="layout",
            rank=1,
            instance="p1",
            pid=101,
            gpu_pci="0000:03:00.0" if match else "0000:04:00.0",
        ),
    )
    primary.poll()
    remote.poll()
    assert not primary.path.read_bytes()
    comm(task, kind, provisional=False)
    tick(task)
    (first,) = records(task)
    assert not first.hardware and first.symptom == ("wait" if kind == "H1" else "slow")
    counter.write_text("ue: 1\nce: 0\n")
    primary.poll()
    remote.poll()
    reply = lines(tmp_path / "other/hardware/p1.jsonl")
    assert len(reply) == 1 and reply[0]["incident"] == ["communication", "c", 23]
    # An independent completion and common update can overtake the device reply.
    update(task, 2)
    if kind == "H1":
        comm(task, "resolved")
    before = tick(task)[0]
    assert before["action"] == "CONTINUE"
    if kind == "H1":
        assert records(task)[0].symptom == "wait_cleared"
    remote.peer.sendall((json.dumps(reply[0]) + "\n").encode())
    packet = json.loads(primary.peer.recv(65536))
    assert len(lines(primary.path)) == 1
    append(tmp_path / "hardware/p1.jsonl", packet)
    assert tick(task)[0] == before
    if match:
        (changed,) = records(task)
        assert changed.event_id == first.event_id and changed.common_update == 2
        assert changed.version == (3 if kind == "H1" else 2)
        assert changed.symptom == ("wait_cleared" if kind == "H1" else "slow")
        assert changed.hardware[0].kind == "gpu_ue" and changed.hardware[0].host == "b"
    else:
        assert not records(task)
    append(tmp_path / "hardware/p1.jsonl", packet)
    tick(task)
    assert not records(task)


def test_probe_requests_are_scoped_and_may_be_split(task, relay, tmp_path):
    primary, remote, _ = relay
    comm(task, group="native_p2p", send_local=1, recv_local=0, pair_ordinal=12)
    tick(task)
    (request,) = lines(primary.path)
    assert request["incident"] == ["communication", "c", 1, 0, 12]
    for change in (
        dict(job="different"),
        dict(attempt="old"),
        dict(epoch=0),
        dict(instance="retired"),
        dict(pid=102),
        dict(host="a"),
        dict(incident=["exit", 1, "p1"]),
    ):
        primary.peer.sendall((json.dumps(dict(request, **change)) + "\n").encode())
        remote.poll()
    raw = primary.path.read_bytes()
    primary.peer.sendall(raw[:12])
    remote.poll()
    out = tmp_path / "other/hardware/p1.jsonl"
    assert not out.exists()
    primary.peer.sendall(raw[12:])
    remote.poll()
    assert lines(out)[0]["incident"] == request["incident"]


def test_missing_probe_link_leaves_wait_visible(task, relay):
    primary, remote, _ = relay
    remote.peer.close()
    comm(task)
    tick(task)
    primary.poll()
    assert primary.closed
    (row,) = records(task)
    assert row.symptom == "wait" and not row.hardware
