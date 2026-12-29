"""A checked refusal is a fact for replanning, never an instruction to launch."""

from contextlib import closing
import json
from unittest.mock import Mock

import pytest
from tools.replay_cm import read, tick

from adapters.metastack import MetaStack
from adapters.metastack.incidents import IncidentDesk
from adapters.metastack.operations import SiteReview
from tests.test_assistance import controller, native, wire
from tests.test_c3 import OP, SCOPE, help_record, resource
from tests.test_cm import checkpoint
from tests.test_operations import prepared


def test_late_bound_withdrawal_cannot_cancel_the_next_request(controller):
    new = "d" * 16
    reason = "invalidated_request"
    assert not controller.send(f"SOP3:NEED:{OP}:30000:v[0001-0002]").rc
    assert not controller.send(wire(request=OP, reason=reason)).rc
    done = wire(2, "withdrawn", reason=reason)
    assert controller.send(done).rc
    assert not controller.send("SOP3:CANCEL:" + OP).rc
    assert not controller.send(f"SOP3:NEED:{new}:30000:v[0001-0002]").rc
    result = controller.send(done)
    assert not result.rc and result.mail.startswith("QUEUED:" + new)
    assert not controller.send(done).rc


def test_review_requires_verified_scope_and_unused_request(tmp_path):
    desk = IncidentDesk(tmp_path)
    desk.consume(help_record("/interrupted", reason="capacity_deadline", request=OP))
    (key,) = desk.cases
    desk.claim(key, 1, "operator")
    info = dict(actor="operator", proof="verified")

    def review(revision=1, scope=SCOPE, **kw):
        return desk.review_job(key, revision, tmp_path, lambda _: (scope, ["a"]), **kw)

    assert not review(**info)
    desk.consume(resource("NO_CAPACITY"))
    assert not review()
    assert not review(actor="operator")
    assert not review(actor="other", proof="seen")
    assert not review(2, **info)
    assert not review(scope=("1", "stale", 3), **info)
    assert not (tmp_path / "recheck.json").exists()
    assert review(**info)
    assert desk.status("1")["pending"]["training"] == [key]
    with pytest.raises(ValueError, match="training outcome"):
        desk.operator(key, 1, "operator", "resolved", "seen")
    desk.consume(help_record(revision=2, state="withdrawn", reason="capacity_deadline"))
    assert not review(**info)
    assert desk.status("1")["pending"]["training"] == [key]
    assert not desk.status("1")["pending"]["help"]
    desk.consume(
        help_record(
            revision=3, ticket="c" * 16, reason="invalidated_request", request="f" * 16
        )
    )
    desk.consume(resource("DELIVERED").replace(OP, "f" * 16))
    assert not desk.review_job(
        next(reversed(desk.cases)), 3, tmp_path, lambda _: (SCOPE, ["a"])
    )


def test_renewed_minimum_uses_current_checkpoint(tmp_path):
    task, s = prepared(tmp_path)
    with closing(s):
        s.port.scope = ("7", "run", 0)
        s.assistance.connect(s.port)
        s.bound_assistance = True
        s.port.withdraw_need.side_effect = TimeoutError
        data = tmp_path / "ckpt/iter_0000001/rank.pt"
        data.rename(data.with_suffix(".offline"))
        tick(task)
        assert s.hold["status"] == "UNCONFIRMED"
        checkpoint(task, 2)
        old = s.need
        last = s.assistance.last
        expected = dict(
            job="7",
            attempt="run",
            epoch=0,
            ticket=last.ticket,
            revision=last.revision,
            request=old.request_id,
            allocation=["a"],
            status="NO_CAPACITY",
        )
        path = tmp_path / "recheck.json"
        for bad in [
            dict(ticket="x"),
            dict(revision=0),
            dict(epoch=1),
            dict(request="e" * 16),
            dict(allocation=["b"]),
            dict(status="VERIFIED"),
            dict(action="REPLACE"),
        ]:
            path.write_text(json.dumps(dict(expected, **bad)))
            assert tick(task)[0]["action"] == "WAIT" and s.hold
        s.port.confirm_unused.assert_not_called()
        path.write_text(json.dumps(expected))
        s.port.confirm_unused.side_effect = [TimeoutError(), False, True]
        for _ in range(2):
            assert tick(task)[0]["action"] == "WAIT" and s.hold
        assert s.port.submit.call_count == 1
        tick(task)
        assert s.need.update == 2 and s.need.request_id != old.request_id
        assert not s.hold and not s.activated and not s.checkpoints.launch.called
        assert (
            read(tmp_path / f"reviewed-{old.request_id}.json")["request"]
            == old.request_id
        )
        assert (
            read(tmp_path / f"handover-{old.request_id}.json")["action"] == "withdraw"
        )
        s.port.readback.return_value = None
        tick(task)
        assert s.port.submit.call_count == 2
        assert s.assistance.last.state == "withdrawn"


def test_native_readback_is_read_only():
    client = Mock(current_job_id="7")
    port = MetaStack(client, ["a"], "run", 0)
    ch = port.channel
    ch.sent = OP
    for word in ["OFFER:" + OP + ":b", "NO_CAPACITY:other:none", "UNKNOWN"]:
        ch.s.run.return_value = word
        assert not port.confirm_unused(OP, ["a"])
        assert ch.sent == OP
    ch.s.run.return_value = "NO_CAPACITY:" + OP + ":why-cancelled"
    ch.verify.side_effect = [ValueError("changed allocation"), {}]
    with pytest.raises(ValueError):
        port.confirm_unused(OP, ["a"])
    assert ch.sent == OP and port.confirm_unused(OP, ["a"])
    assert not ch.sent
    assert all(c.args[0] == "squeue" for c in ch.s.run.call_args_list)


@pytest.mark.parametrize(
    "end", ["answered", "withdrawn", "revised", "terminal", "maintenance"]
)
def test_retirement_and_late_answer(tmp_path, end):
    desk = IncidentDesk(tmp_path)
    desk.consume(help_record())
    (key,) = desk.cases

    def poll(key):
        desk.check_progress(key, tmp_path, "a", lambda _: (SCOPE, ["a"]))

    poll(key)
    path = tmp_path / "question.json"
    first = read(path)
    answer = tmp_path / "answer.json"
    answer.write_text(
        json.dumps(dict(question=first, use="training", common=11, progress="advanced"))
    )
    desk = IncidentDesk(tmp_path)
    if end == "terminal":
        desk.confirm_end(SCOPE, "failed", "verified")
        poll(key)
        assert read(path)["host"] is None
        return
    if end == "maintenance":
        SiteReview("site").revise(1, {SCOPE: (tmp_path, "a")})
    if end == "answered":
        poll(key)
        assert read(path)["host"] is None
    if end == "revised":
        desk.consume(help_record(revision=2))
    else:
        desk.consume(help_record(revision=2, state="withdrawn"))
        desk.consume(help_record(revision=3, ticket="c" * 16))
    new = next(reversed(desk.cases))
    poll(new)
    second = read(path)
    if end == "maintenance":
        assert second["case"] == "site" and second["host"] == "a"
        return
    assert second["host"] == "a" and first != second
    assert desk.cases[new]["progress"] == "unconfirmed"
    answer.write_text(
        json.dumps(
            dict(question=second, use="training", common=18, progress="advanced")
        )
    )
    poll(new)
    assert desk.cases[new]["common"] == 18 and read(path)["host"] is None


def test_continuous_interruption_is_announced_once_until_progress(tmp_path):
    from tests.test_c3 import impact

    desk = IncidentDesk(tmp_path)
    desk.consume(resource("NO_CAPACITY"))
    desk.consume(help_record("/interrupted", reason="invalidated_request", request=OP))
    desk.consume(
        help_record(revision=2, state="withdrawn", reason="invalidated_request")
    )
    desk.consume(help_record("/interrupted", revision=3, ticket="c" * 16))

    def blocked():
        return [d for d in desk.deliveries.values() if d["kind"] == "blocked"]

    assert len(blocked()) == 1
    desk.consume(help_record(revision=4, ticket="c" * 16, state="withdrawn"))
    desk.consume(impact().replace(OP, "f" * 16))
    desk.consume(help_record("/interrupted", revision=5, ticket="d" * 16))
    assert len(blocked()) == 2
    assert blocked()[0]["route"] == "superseded"


def test_lookup_gap_and_site_restart(tmp_path):
    log = tmp_path / "controller.log"
    log.write_text(
        resource("NO_CAPACITY")
        + "\n"
        + help_record("/interrupted", reason="invalidated_request", request=OP)
        + "\n"
    )
    desk = IncidentDesk(tmp_path)
    lookup = Mock(side_effect=[TimeoutError, (SCOPE, ["b"]), (SCOPE, ["a"])])
    for expected in (None, ["b"], ["a"]):
        desk = IncidentDesk(tmp_path)
        desk.poll(log, jobs={SCOPE: (tmp_path, lookup)})
        path = tmp_path / "recheck.json"
        assert (read(path)["allocation"] if path.exists() else None) == expected
        assert not desk.status("1")["closed"]
    log.write_text(
        log.read_text()
        + help_record(revision=2, state="withdrawn", reason="invalidated_request")
        + "\n"
    )
    desk.poll(log, jobs={SCOPE: (tmp_path, lookup)})
    assert lookup.call_count == 3


def test_existing_activation_marker_does_not_reopen(tmp_path):
    task, s = prepared(tmp_path)
    with closing(s):
        s.port.scope = ("7", "run", 0)
        s.assistance.connect(s.port)
        s.bound_assistance = True
        old = s.need.request_id
        marker = tmp_path / f"handover-{old}.json"
        marker.write_text(json.dumps(dict(request=old, action="REPLACE")))
        data = tmp_path / "ckpt/iter_0000001/rank.pt"
        data.rename(data.with_suffix(".offline"))
        tick(task)
        ticket = s.assistance.last
        (tmp_path / "recheck.json").write_text(
            json.dumps(
                dict(
                    job="7",
                    attempt="run",
                    epoch=0,
                    ticket=ticket.ticket,
                    revision=ticket.revision,
                    request=old,
                    allocation=["a"],
                    status="NO_CAPACITY",
                )
            )
        )
        s.port.confirm_unused.return_value = True
        checkpoint(task)
        assert tick(task)[0]["action"] == "WAIT" and s.hold
        s.port.confirm_unused.assert_not_called()
        assert read(marker)["action"] == "REPLACE"
        assert s.port.submit.call_count == 1 and not s.activated
