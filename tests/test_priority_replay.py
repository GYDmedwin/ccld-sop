"""One Job owner for a request interrupted by normal telemetry processing."""

import json
from pathlib import Path
import socket
import struct
from tempfile import TemporaryDirectory

import pytest

from adapters.reroute import listen
from ccld_sop.reroute import request_id
from tests.test_flight_job import ready, task


@pytest.fixture
def connected(ready, monkeypatch):
    planner, report = ready
    with TemporaryDirectory(dir="/tmp") as td:
        root = Path(td)
        monkeypatch.setattr(planner, "root", root)
        with listen(planner) as wait, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(1)
            client.connect(str(root / "route.sock"))
            yield planner, report, client, wait


def encoded(report):
    return json.dumps(report).encode() + b"\n"


def test_deferred_listener_services_only_once_and_returns_to_observations(connected):
    planner, report, client, wait = connected
    client.sendall(encoded(report))
    assert wait(0, defer=True)
    assert not planner.inbox._transport_health.expected
    wait(0, at="events")
    assert not wait(0)  # the controlled outer wait must not accept twice
    wire = client.makefile("rb").read()
    assert struct.unpack("<QQii32s", wire) == (42, 65, 17, 0, request_id(report).encode())
    assert planner.inbox._transport_health.expected == (42, 65, 1, 0, request_id(report))
    assert planner.reroute(report)["action"] == "WAIT"


@pytest.mark.parametrize("hold", [True, False])
def test_incomplete_request_is_rechecked_against_current_state(connected, hold):
    planner, report, client, wait = connected
    payload = encoded(report)
    wait(0, at="events")  # connected, nothing written
    client.sendall(payload[:-1])
    wait(0, at="events")
    assert not (planner.root / "reroute.jsonl").exists()
    if hold:
        (planner.root / "hold.json").write_text("{}")
    client.sendall(payload[-1:])
    wait(0, at="events")
    result = json.loads((planner.root / "reroute.jsonl").read_text())
    assert (result["action"] == "REPLAY") == (not hold)
    assert bool(client.recv(256)) == (not hold)


@pytest.mark.parametrize("invalidator", ["exit", "skipped", "down", "cursor", "malformed", "epoch"])
def test_new_negative_evidence_prevents_early_grant(connected, invalidator):
    planner, report, client, wait = connected
    if invalidator == "epoch":
        report["epoch"] += 1
    client.sendall(encoded(report))
    inbox = planner.inbox
    if invalidator == "exit":
        planner.view.exits[1] = 1
    elif invalidator == "skipped":
        inbox.skipped = True
    elif invalidator == "down":
        planner.down.add("a")
    elif invalidator in ("cursor", "malformed"):
        # A completion just reached disk but has not reached the aggregate view.
        row = dict(event="progress", id=42, rank=0, completed=65, paths=2, primary=0,
                   primary_bytes=0, backup_bytes=0, primary_lid=5, backup_lid=6,
                   lids=[5, 6, 0, 0], hca_bytes=[0]*4)
        (inbox.root / "transport-0.jsonl").write_bytes(
            encoded(row) if invalidator == "cursor" else b"bad-json\n"
        )
    wait(0, at="events")
    assert not client.recv(256) and not inbox._transport_health.expected
    if invalidator == "cursor":
        assert inbox._transport_health.cursor[42, 0]["completed"] == 65
        assert not list(inbox.lines(inbox.root / "transport-0.jsonl"))
    if invalidator == "malformed":
        assert inbox._transport_health.invalid


def test_incomplete_connection_expires_without_authorizing(connected, monkeypatch):
    from adapters import reroute

    planner, report, client, wait = connected
    now = reroute.time.monotonic_ns()
    client.sendall(encoded(report)[:-1])
    wait(0, at="events")
    monkeypatch.setattr(reroute.time, "monotonic_ns", lambda: now + 3_000_000_000)
    wait(0, at="events")
    assert not client.recv(256)
    assert not (planner.root / "reroute.jsonl").exists()
