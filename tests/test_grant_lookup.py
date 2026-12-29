"""Optional delivery reads must be tied to the original claim and native state."""

from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from adapters.metastack.shared import Shared
from ccld_sop.capacity import Request
from ccld_sop.opportunity import Work
from adapters.sharing import Sharing
from tests.test_sharing import healthy, keep, positive


def adapter():
    manager = Mock(current_job_id="1")
    ch = manager.recovery_channel.return_value
    ch.sent = None
    ch.verify.return_value = dict(
        JobId="1",
        JobState="RUNNING",
        NodeList="v[0001-0002]",
        StartTime="now",
        Restarts="0",
    )
    ch.s.fields.side_effect = lambda line: dict(x.split("=") for x in line.split())
    return Shared(manager, healthy.hosts, "run", 0), ch


def evidence(req):
    nodes = (*req.retained, "v0006")
    rows = "\n".join(
        f"NodeName={n} State=ALLOCATED GresUsed=gpu:8(IDX:0-7) Comment=SOP2/IN_USE/1"
        for n in nodes
    )
    return f"DELIVERED:{req.request_id}:v0006", rows


@pytest.fixture
def pending():
    port, ch = adapter()
    req = Request("1", "run", 0, "a" * 16, 74, 0, 1, healthy.hosts)
    port.move(req, "v0002", Work(74, 200, 2, 50000, 100000, 3500), 30000)
    ch.s.run.reset_mock()
    return port, ch, req


def test_default_port_uses_live_state_while_only_claim_is_blocked(tmp_path):
    port, ch = adapter()
    planner = SimpleNamespace(
        inbox=SimpleNamespace(binding=dict(epoch=0, attempt="run")),
        updated=74,
        root=tmp_path,
        manager=SimpleNamespace(job_name="A"),
    )
    session = Sharing(
        planner, port, "1", profile={"bottleneck_host": "v0002"}, budget_ms=30000
    )
    session.evaluate(healthy, keep, positive())
    req = session.move
    comment, rows = evidence(req)
    ch.s.run.reset_mock()
    ch.s.run.side_effect = [
        comment.replace("DELIVERED", "OFFER"),
        comment,
        rows,
        comment,
    ]
    stalled = Future()
    ch.readback.side_effect = lambda: stalled.result(timeout=5)
    try:
        session.poll()
        session.evaluate(healthy, keep, positive())
        primary = session.receiving
        assert primary and not primary.done()
        progress = replace(healthy, common_update=81)
        session.evaluate(
            progress, keep, dict(positive(), from_step=80, redo_now_tokens=6)
        )
        session.lookup.result(timeout=2)
        session.poll()
        confirmed = session.grant
        assert confirmed == dict(
            request=req.request_id,
            status="DELIVERED",
            new_host="v0006",
            allocation=[*req.retained, "v0006"],
        )
        ch.verify.assert_called_with(confirmed["allocation"])
        stalled.set_result(dict(confirmed, donor="late"))
        primary.result(timeout=2)
        session.poll()
        assert session.grant is confirmed
        ch.readback.assert_called_once_with()
        assert all("update" not in c.args for c in ch.s.run.call_args_list)
    finally:
        stalled.cancel()
        session.close()


@pytest.mark.parametrize("stage", ["OFFER", "QUEUED", "NO_CAPACITY"])
def test_no_unconfirmed_grant(pending, stage):
    port, ch, req = pending
    ch.s.run.return_value = f"{stage}:{req.request_id}:v0006"
    assert port.lookup_delivery(req) is None
    ch.readback.assert_not_called()


def test_only_the_original_optional_request_can_be_checked(pending):
    port, ch, req = pending
    for change in (
        dict(epoch=1),
        dict(attempt="rerun"),
        dict(request_id="b" * 16),
        dict(minimum=1),
        dict(retained=("v0001",)),
        dict(update=75),
    ):
        with pytest.raises(ValueError):
            port.lookup_delivery(replace(req, **change))
    ch.s.run.assert_not_called()


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_request",
        "retained",
        "device",
        "draining",
        "owner",
        "missing",
        "membership",
        "superseded",
        "different_node",
    ],
)
def test_lookup_requires_unchanged_delivery_and_membership(pending, fault):
    port, ch, req = pending
    comment, rows = evidence(req)
    reply = [comment, rows, comment]
    if fault == "membership":
        ch.verify.side_effect = ValueError("CM and controller differ")
    else:
        pos, old, new = {
            "wrong_request": (0, req.request_id, "b" * 16),
            "retained": (0, "v0006", "v0001"),
            "device": (1, "gpu:8", "gpu:7"),
            "draining": (1, "ALLOCATED", "ALLOCATED+DRAIN"),
            "owner": (1, "IN_USE/1", "IN_USE/2"),
            "missing": (1, rows.splitlines()[1], ""),
            "superseded": (2, "DELIVERED", "NO_CAPACITY"),
            "different_node": (2, "v0006", "v0005"),
        }[fault]
        reply[pos] = reply[pos].replace(old, new)
    ch.s.run.side_effect = reply
    with pytest.raises((ValueError, KeyError)):
        port.lookup_delivery(req)
    ch.readback.assert_not_called()
    assert all("update" not in c.args for c in ch.s.run.call_args_list)
