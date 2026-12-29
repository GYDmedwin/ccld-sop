"""A pause in automatic restart requires the job owner's attention."""

import pytest

from tests.test_c3 import OP, SCOPE, controller, device, help_record, impact, native
from adapters.metastack.incidents import IncidentDesk


@pytest.mark.parametrize(
    "reason, detail",
    [
        ("unchanged_input_conflict", "conflicting execution requirements"),
        ("retry_no_progress", "no verified progress"),
    ],
)
def test_one_user_action_survives_replay_and_delivery(tmp_path, controller, reason, detail):
    desk = IncidentDesk(tmp_path)
    line = help_record(reason=reason)
    for _ in range(2):
        receipt = controller.send(line.split("record=")[1])
        assert receipt.rc == 0 and receipt.mail == "-" and not receipt.count
        desk.consume(line)
    (key,) = desk.cases
    (notice,) = desk.deliveries.values()
    assert (notice["channel"], notice["kind"]) == ("user", "intervention")
    assert detail in notice["text"] and "update 8" in notice["text"]
    assert "interrupted" not in notice["text"]
    sent = []
    desk.deliver(lambda k, n: sent.append(k) or "inbox")
    desk = IncidentDesk(tmp_path)
    desk.consume(help_record("/interrupted", revision=2, reason=reason))
    desk.deliver(lambda k, n: sent.append(k) or "inbox")
    assert len(sent) == 1 and len(desk.deliveries) == 1
    assert desk.case_status(key)["pending"]["help"] == [key]
    assert not desk.devices and not desk.transfers
    desk.confirm_end(SCOPE, "failed", "verified outcome")
    assert desk.status("1")["closed"]


def test_withdrawal_retires_notice_but_does_not_confirm_resumption(tmp_path):
    desk = IncidentDesk(tmp_path)
    reason = "retry_no_progress"
    desk.consume(help_record("/interrupted", reason=reason))
    desk.consume(help_record(reason=reason, revision=2, state="withdrawn"))
    assert next(iter(desk.deliveries.values()))["route"] == "superseded"
    assert desk.status("1")["pending"]["training"]
    desk.consume(impact(action="restart"))
    assert desk.status("1")["closed"]


def test_current_blocker_supersedes_unsent_review_but_never_clears_a_device(tmp_path):
    desk = IncidentDesk(tmp_path)
    desk.consume(help_record("/interrupted"))
    desk.consume(help_record("/interrupted", revision=2, reason="unchanged_input_conflict"))
    desk.consume(device("CHECKING"))
    pending = [n["kind"] for n in desk.deliveries.values() if n["route"] == "pending"]
    assert pending == ["intervention"]
    desk.confirm_end(SCOPE, "cancelled", "verified cancellation")
    state = desk.status("1")["pending"]
    assert state["device"] and not state["dispatch"] and not state["help"]


def test_pending_handoff_still_requires_site_review(tmp_path):
    desk = IncidentDesk(tmp_path)
    desk.consume(help_record(reason="retry_no_progress", request=OP))
    (notice,) = desk.deliveries.values()
    assert (notice["channel"], notice["kind"]) == ("operator", "review")
    desk.confirm_end(SCOPE, "failed", "verified outcome")
    assert desk.status("1")["pending"]["help"]


def test_failure_before_dispatch_still_notifies_the_user(tmp_path):
    desk = IncidentDesk(tmp_path)
    desk.consume(help_record("/interrupted", reason="retry_no_progress"))
    desk.confirm_end(SCOPE, "failed", "verified failure")
    desk = IncidentDesk(tmp_path)
    state = desk.status("1")["pending"]
    assert state["dispatch"] and not state["help"] and not state["training"]
    sent = []
    desk.deliver(lambda k, n: sent.append(n["kind"]) or "inbox")
    assert sent == ["intervention"] and desk.status("1")["closed"]
