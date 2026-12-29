"""The job independently authorizes the first unfinished receive on a registered link."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import struct
from tempfile import TemporaryDirectory

import pytest

from tests.test_cm import task, tick, update
from adapters.flight import FlightHealth
from adapters.reroute import listen
from ccld_sop.reroute import request_id


@pytest.fixture
def ready(task):
    update(task, 1)
    tick(task)
    p = task.ctx.sop_planner
    health = p.inbox._transport_health = FlightHealth()
    for rank in (0, 1):
        health.edges[42, rank] = dict(
            event="both_rts",
            peer=1 - rank,
            tx=rank,
            pid=100 + rank,
        )
    report = dict(
        job="train",
        **p.inbox.binding,
        kind="inflight",
        pid=100,
        instance="p0",
        src=1,
        dst=0,
        status=5,
        cid=42,
        seq=65,
        completed=64,
        posted=68,
        tag=17,
        ready=True,
    )
    return p, report


@pytest.mark.parametrize(
    "change",
    [
        dict(epoch=True),
        dict(src=3),
        dict(dst=1),
        dict(instance="other"),
        dict(pid=101),
        dict(seq=66),
        dict(cid=43),
        dict(completed=62),
        dict(posted=63),
        dict(status=0),
        dict(ready=1),
        dict(tag=2**31),
    ],
)
def test_changed_witness_does_not_permit_replay(ready, change):
    p, report = ready
    assert p.reroute({**report, **change})["action"] == "WAIT"
    assert not p.inbox._transport_health.expected


def test_cursor_past_failed_frame_is_not_replayable(ready):
    p, report = ready
    p.inbox._transport_health.cursor[42, 1] = dict(completed=65, backup_bytes=0)
    assert p.reroute(report)["action"] == "WAIT"


@pytest.mark.parametrize("hold", [True, False])
def test_same_native_report_changes_decision_when_handoff_pending(ready, monkeypatch, hold):
    p, report = ready
    with TemporaryDirectory(dir="/tmp") as td:
        root = Path(td)
        monkeypatch.setattr(p, "root", root)
        if hold:
            (root / "hold.json").write_text("{}")

        def send():
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(3)
                s.connect(str(root / "route.sock"))
                s.sendall(json.dumps(report).encode() + b"\n")
                return s.makefile("rb").read()

        with listen(p) as wait, ThreadPoolExecutor(max_workers=1) as pool:
            response = pool.submit(send)
            wait(2)
            wire = response.result(timeout=3)
        row = json.loads((root / "reroute.jsonl").read_text())
        if hold:
            assert row["reason"] == "job_action_pending"
            assert not wire and not p.inbox._transport_health.expected
        else:
            assert row["action"] == "REPLAY"
            identity = request_id(report)
            assert struct.unpack("<QQii32s", wire) == (42, 65, 17, 0, identity.encode())
            assert p.inbox._transport_health.expected == (42, 65, 1, 0, identity)
            assert p.reroute(report)["action"] == "WAIT"
        assert p.reports.last is None
