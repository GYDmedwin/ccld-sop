"""Two advisory streams, a scheduler reply and a real controller extension."""

from contextlib import closing
from dataclasses import replace
from unittest.mock import Mock
import pytest

from tools.replay_cm import read, tick
from adapters.assistance import JobAssistance
from adapters.coordination import Coordination
from adapters.metastack.operations import read_assistance
from tests.test_cm import task, write, update, checkpoint
from tests.test_impact import controller, native


def wire(
    revision=1,
    state="open",
    reason="no_recovery_point",
    request="-",
    epoch=3,
    ticket="a" * 16,
):
    return f"SOP3:HELP:attempt1/{epoch}/{revision}/123/{ticket}/{state}/{reason}/8/{request}"


def operation(epoch=3):
    return (
        f"SOP3:IMPACT:attempt1/{epoch}/1/123/{'b'*16}/restart/resumed/8/9/pending/-/-/-"
    )


def query(controller, scope=("1", "attempt1", 3)):
    line = controller.receipts[-1].row
    site = Mock()
    site.run.return_value = "JobId=1 JobState=RUNNING Restarts=0 SystemComment=" + line
    site.fields.side_effect = lambda text: dict(
        f.split("=", 1) for f in text.split() if "=" in f
    )
    result = read_assistance(site, scope)
    site.run.assert_called_once_with("scontrol", "-o", "show", "job", "1")
    return result


def test_pending_owner_and_withdrawal_are_not_executions(task, controller):
    p = task.ctx.sop_planner
    with closing(Coordination(p, controller.bind(p), "1", budget_ms=500)) as s:
        update(task, 1)
        write(task, 1, "process_exit", code=4)
        for _ in range(3):
            tick(task)
        p.assistance.future.result(3)
        opened = query(controller)
        assert opened == replace(p.assistance.last, job="1")
        assert opened.common == 1 and not p.reports.last
        checkpoint(task)
        assert tick(task)[0]["action"] == "RESTART_SAME"
        assert not s.hold
    assert len(controller.receipts) == 2
    closed = query(controller)
    assert closed.ticket == opened.ticket and closed.state == "withdrawn"
    assert all(not r.count and r.mail == "-" for r in controller.receipts)
    assert not p.assistance.pending and read(p.assistance.cursor) == 2


@pytest.mark.parametrize("order", ["impact", "help"])
def test_independent_streams_preserve_offer_and_duplicate_delivery(controller, order):
    req = "f" * 16
    queued = controller.send(f"SOP3:NEED:{req}:30000:v[0001-0002]")
    assert queued.mail.startswith("QUEUED:")
    first, second = (wire(), operation()) if order == "help" else (operation(), wire())
    a = controller.send(first)
    assert a.rc == 0 and a.count == (order == "impact")
    assert controller.send("offer").mail.startswith("OFFER:")
    b = controller.send(second)
    assert not b.rc and b.count == b.owner == b.queue == 1
    assert wire() in b.row and operation() in b.row
    assert query(controller).state == "open"
    for msg in (first, second, wire(2, "withdrawn")):
        replay = controller.send(msg)
        assert replay.rc == 0 and replay.count == 1
        assert replay.notice == b.notice and replay.mail == b.mail
    assert query(controller).state == "withdrawn"
    assert controller.send(wire()).rc != 0
    assert controller.send(wire(3)).rc != 0
    assert controller.send(wire(3, ticket="c" * 16)).rc == 0
    assert controller.send(wire(4, epoch=2)).rc != 0
    assert controller.send(operation(4)).rc == 0
    assert controller.send(wire(5, "withdrawn", ticket="c" * 16)).rc != 0
    with pytest.raises(ValueError, match="generation"):
        query(controller, ("1", "attempt1", 4))


def test_hold_and_foreign_messages_do_not_change_permissions(controller):
    assert controller.send(wire(1, "withdrawn")).rc
    old = controller.send(wire(reason="handoff_unknown", request="b" * 16))
    assert old.rc == 0 and not old.count
    assert query(controller).request == "b" * 16
    for invalid in (
        wire(2, "withdrawn", reason="handoff_unknown"),
        wire(2, "open", reason="restart_unconfirmed", request="c" * 16),
        wire(2, ticket="c" * 16),
        wire(2, reason="-"),
        wire(0),
        wire(3) + "junk",
        wire(2, "closed"),
        wire(2).replace("attempt1", "other"),
        wire(2, request="a" * 15 + "-"),
        wire(3, reason="bad reason"),
        operation(2),
        operation().replace("attempt1", "other"),
    ):
        reply = controller.send(invalid)
        assert (
            reply.rc and reply.row == old.row and not reply.count and reply.mail == "-"
        )
    free = controller.send("foreign")
    assert controller.send(wire(4)).row == free.row == "reserved"
    with pytest.raises(ValueError, match="unavailable"):
        query(controller)
    assert controller.send("requeue").row == "reserved"
    assert controller.send(wire(1, epoch=5)).rc


def test_failed_delivery_replays_same_operator_ticket(task, controller):
    p = task.ctx.sop_planner
    port = controller.bind(p)
    original = port.report_assistance

    def lost(row):
        original(row)
        raise TimeoutError

    port.report_assistance = lost
    with closing(Coordination(p, port, "1", budget_ms=1000)):
        p.assistance.request("handoff_unknown", None, "d" * 16)
    assert p.assistance.pending and not p.assistance.cursor.exists()
    port.report_assistance = original
    with closing(JobAssistance(p.inbox)) as retry:
        retry.connect(port)
    a, b = controller.receipts
    assert a.row == b.row and not retry.pending and not a.count and not b.count
    assert query(controller).common is None
    with pytest.raises(ValueError):
        port.report_assistance(replace(p.assistance.last, epoch=1))
    with pytest.raises(ValueError):
        port.report_assistance(replace(p.assistance.last, reason="free form"))
