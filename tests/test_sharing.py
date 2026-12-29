from concurrent.futures import Future, ThreadPoolExecutor, wait
from threading import Barrier
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from adapters.sharing import Sharing
from tools.prepare_metastack import ROOT
from ccld_sop.opportunity import Work
from ccld_sop.policy import Action, Evidence, Plan


def positive():
    return dict(
        verdict="optional_gain",
        quote_id="price",
        tokens_per_update=6,
        remaining_tokens=1200,
        redo_now_tokens=12,
        forecast={"low": 120},
        rates={"fast_window": 60},
        handover={"slow": 3.5},
        window=[42, 73],
        conservative_saved_s=3,
        from_step=72,
    )


@pytest.fixture
def session(tmp_path, request):
    p = SimpleNamespace(
        inbox=SimpleNamespace(binding={"epoch": 0, "attempt": "run"}),
        updated=74,
        root=tmp_path,
        manager=SimpleNamespace(job_name="A"),
    )
    port = Mock(supports_delivery_lookup=getattr(request, "param", False))
    session = Sharing(
        p, port, "1", profile={"bottleneck_host": "v0002"}, budget_ms=30000
    )
    yield session
    session.close()


healthy = Evidence(("v0001", "v0002"), 74)
keep = Plan(Action.CONTINUE, "progress_confirmed", healthy.hosts)
plan = dict(
    action=Action.REPLACE,
    reason="earlier_completion",
    target=["v0001", "v0006"],
    original=list(healthy.hosts),
    from_step=72,
)


def submit(session):
    session.evaluate(healthy, keep, positive())
    assert session.move.minimum == 0 and session.port.move.call_count == 1
    assert session.port.move.call_args.args[2] == Work(74, 200, 2, 50000, 100000, 3500)
    assert not session.port.submit.called
    return session.move


def offer(session):
    req = submit(session)
    session.port.status.return_value = "OFFER"
    session.poll()
    session.port.readback.return_value = dict(
        request=req.request_id,
        status="DELIVERED",
        new_host="v0006",
        allocation=["v0001", "v0002", "v0006"],
    )
    session.evaluate(healthy, keep, positive())
    assert session.ask(healthy, {})["candidate"] == "v0006"
    return req


def test_queued_refresh_and_withdrawal(session):
    req = submit(session)
    session.port.status.return_value = "QUEUED"
    session.poll()
    assert session.ask(healthy, {})["candidate"] is None
    session.evaluate(healthy, keep, positive())
    assert session.port.move.call_count == 1
    current = replace(healthy, common_update=81)
    session.evaluate(current, keep, dict(positive(), from_step=80, redo_now_tokens=6))
    assert session.port.move.call_count == 2 and session.move == req
    session.evaluate(current, keep, dict(positive(), verdict="no_robust_gain"))
    session.port.cancel.assert_called_once_with(req)
    assert not session.port.readback.called and not session.port.release.called


def test_no_claim_after_epoch_change(session):
    req = submit(session)
    session.port.status.return_value = "OFFER"
    session.poll()
    session.planner.inbox.binding["epoch"] += 1
    session.evaluate(healthy, keep, positive())
    session.port.cancel.assert_called_once_with(req)
    assert not session.port.readback.called


def test_abandon_delivered_node(session):
    req = offer(session)
    session.port.release.return_value = {"NodeList": "v[0001-0002]"}
    session.evaluate(healthy, keep, dict(positive(), verdict="no_robust_gain"))
    session.port.release.assert_called_once_with(req, "v0006", list(healthy.hosts))
    assert not session.port.acknowledge.called
    session.port.cancel.assert_called_once_with(req)
    assert [x[0] for x in session.port.method_calls][-2:] == ["release", "cancel"]
    assert session.move is session.grant is session.priced is None
    session.port.reset_mock()
    assert submit(session).request_id != req.request_id


@pytest.fixture
def in_flight(session):
    """Hold only the native reply while the manager processes more updates."""
    req = submit(session)
    reply = Future()
    session.port.async_readback = True
    session.port.status.return_value = "OFFER"
    session.port.readback.side_effect = lambda: reply.result(timeout=5)
    session.poll()
    session.evaluate(healthy, keep, positive())
    pending = session.receiving
    assert pending is not None and not pending.done()

    delivery = dict(
        request=req.request_id,
        status="DELIVERED",
        new_host="v0006",
        allocation=["v0001", "v0002", "v0006"],
    )

    def receive(receipt=delivery):
        if isinstance(receipt, Exception):
            reply.set_exception(receipt)
        else:
            reply.set_result(receipt)
        assert not wait([pending], timeout=2).not_done
        session.poll()

    try:
        yield req, receive
    finally:
        reply.cancel()


@pytest.mark.parametrize("session", [True], indirect=True)
@pytest.mark.parametrize(
    "reply", [None, TimeoutError("late"), RuntimeError("site down")]
)
def test_missing_lookup_keeps_original_request_live(session, in_flight, reply):
    req, receive = in_flight
    session.port.lookup_delivery.side_effect = [reply]
    change = dict(positive(), verdict="no_typical_gain")
    session.evaluate(healthy, keep, change)
    assert not wait([session.lookup], timeout=2).not_done
    session.poll()
    session.evaluate(healthy, keep, change)
    session.port.lookup_delivery.assert_called_once_with(req)
    assert session.receiving and not session.grant
    assert not session.port.cancel.called and not session.port.release.called
    receive()
    assert session.grant["request"] == req.request_id
    session.port.readback.assert_called_once_with()


@pytest.mark.parametrize("session", [True], indirect=True)
@pytest.mark.parametrize("fault", ["OFFER", "NO_CAPACITY", "foreign", "membership"])
def test_unverified_lookup_never_changes_assignment(session, in_flight, fault):
    req, receive = in_flight
    session.port.lookup_delivery.return_value = dict(
        status=fault if fault in ("OFFER", "NO_CAPACITY") else "DELIVERED",
        request="foreign" if fault == "foreign" else req.request_id,
        new_host="v0006",
        allocation=(
            ["v0001", "v0006"] if fault == "membership" else [*healthy.hosts, "v0006"]
        ),
    )
    session.evaluate(healthy, keep, dict(positive(), from_step=74))
    session.lookup.result(timeout=2)
    with pytest.raises(ValueError):
        session.poll()
    assert session.receiving and not session.grant and not session.approval
    assert not session.port.cancel.called and not session.port.release.called
    receive()


@pytest.mark.parametrize("session", [True], indirect=True)
def test_original_wins_while_lookup_is_in_flight(session, in_flight):
    req, receive = in_flight
    stalled = Future()
    session.port.lookup_delivery.side_effect = lambda r: stalled.result(timeout=3)
    session.evaluate(healthy, keep, dict(positive(), from_step=74))
    probe = session.lookup
    receive()
    assert session.grant["request"] == req.request_id
    stalled.set_result(dict(session.grant))
    assert not wait([probe], timeout=2).not_done or probe.cancelled()
    session.poll()
    assert session.lookup is None and session.receiving is None
    assert session.log.read_text().count("move_delivery") == 1


def test_async_delivery_rechecks_current_checkpoint(session, in_flight):
    req, receive = in_flight
    progress = replace(healthy, common_update=91)
    session.planner.updated = progress.common_update
    latest = dict(
        positive(),
        window=[58, 89],
        from_step=88,
        remaining_tokens=1098,
        redo_now_tokens=18,
    )
    session.poll()
    session.evaluate(progress, keep, latest)
    quoted = session.ask(progress, {})
    assert quoted["candidate"] is None and quoted["update"] == 91
    assert quoted["quote_id"] == req.request_id
    assert session.port.move.call_count == session.port.status.call_count == 1
    assert session.approval is session.grant is None

    receive()
    assert session.receiving is None and session.approval is None
    assert session.ask(progress, {})["candidate"] == "v0006"
    assert not session.activated
    placement = Plan(
        Action.REPLACE, "earlier_completion", tuple(plan["target"]), "whole_job", 88
    )
    session.evaluate(progress, placement, dict(latest, verdict="replace"))
    assert session.approval["request"] == req.request_id
    assert session.approval["from_step"] == 88
    with pytest.raises(ValueError, match="unauthorized"):
        session.handover(dict(session.approval, from_step=72), proofs)
    session.port.acknowledge.return_value = "VERIFIED"
    session.port.release.return_value = {"JobId": "1"}
    result = session.handover(dict(session.approval), proofs)
    assert result["first"] == 89
    session.port.reconcile.assert_called_once_with(req, ["v0001", "v0002", "v0006"])
    session.port.readback.assert_called_once_with()
    session.port.acknowledge.assert_called_once()
    session.port.release.assert_called_once_with(req, "v0002", plan["target"])
    session.port.cancel.assert_not_called()


def test_late_delivery_returns_unused_host_only_after_receipt(session, in_flight):
    req, receive = in_flight
    progress = replace(healthy, common_update=261)
    session.planner.updated = progress.common_update
    lost = dict(
        positive(),
        remaining_tokens=78,
        redo_now_tokens=1134,
        verdict="too_late",
        conservative_saved_s=None,
    )
    session.poll()
    session.evaluate(progress, keep, lost)
    session.cancel("withdraw_while_claiming")
    assert session.move == req and session.receiving is not None
    assert not session.port.cancel.called and not session.port.release.called
    receive()
    session.port.release.return_value = {"NodeList": "v[0001-0002]"}
    session.evaluate(progress, keep, lost)
    session.port.release.assert_called_once_with(req, "v0006", list(healthy.hosts))
    session.port.cancel.assert_called_once_with(req)
    assert [x[0] for x in session.port.method_calls][-2:] == ["release", "cancel"]
    assert session.move is session.grant is session.approval is None
    assert not session.activated and not session.port.acknowledge.called


def test_async_offer_expired(session, in_flight):
    req, receive = in_flight
    receive(dict(request=req.request_id, status="NO_CAPACITY"))
    session.port.cancel.assert_called_once_with(req)
    session.port.release.assert_not_called()
    assert session.move is session.grant is session.receiving is None


@pytest.mark.parametrize(
    "receipt",
    [
        None,
        dict(status="NO_CAPACITY", request="foreign"),
        dict(
            status="DELIVERED",
            request="foreign",
            new_host="v0006",
            allocation=["v0001", "v0002", "v0006"],
        ),
        dict(status="DELIVERED", new_host="v0006", allocation=["v0001", "v0006"]),
        dict(status="DELIVERED", new_host="v0006", allocation=None),
        dict(status="DELIVERED", new_host="v0006", allocation=["v0001", 2, "v0006"]),
        TimeoutError("lost delivery reply"),
    ],
)
def test_unknown_async_claim_never_mutates_allocation(session, in_flight, receipt):
    req, receive = in_flight
    if isinstance(receipt, dict):
        receipt = {"request": req.request_id, **receipt}
    with pytest.raises((ValueError, RuntimeError, TimeoutError)):
        receive(receipt)
    session.cancel("unknown_claim")
    assert session.receiving is not None
    assert session.move == req and session.grant is session.approval is None
    assert not session.port.cancel.called and not session.port.release.called
    assert not session.activated and not session.port.acknowledge.called


def proofs(activation):
    return [
        dict(
            activation,
            step=activation["checkpoint"] + 1,
            host=h,
            rank=i,
            state="state",
            gradient="gradient",
        )
        for i, h in enumerate(activation["hosts"])
    ]


def approve(session):
    req = offer(session)
    placement = Plan(
        Action.REPLACE, "earlier_completion", tuple(plan["target"]), "whole_job", 72
    )
    session.evaluate(healthy, placement, dict(positive(), verdict="replace"))
    return dict(
        plan, request=req.request_id, job="A", attempt="run", epoch=0, scope="whole_job"
    )


def test_proof_before_release(session, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / ".build"))
    authorized = approve(session)
    req = session.move
    session.port.acknowledge.return_value = "VERIFIED"
    session.port.release.return_value = {"JobId": "1"}

    def conflict(a):
        x = proofs(a)
        x[0]["state"] = "bad"
        return x

    with pytest.raises(ValueError):
        session.handover(authorized, conflict)
    assert session.hold["reason"] == "invalid_first_commit"
    assert session.hold["request"] == req.request_id
    assert not session.port.acknowledge.called
    assert not session.port.cancel.called
    assert not session.port.release.called
    with pytest.raises(ValueError, match="on hold"):
        session.handover(authorized, proofs)
    assert not session.port.release.called


def test_exclusive_consumer(session):
    authorized = approve(session)
    req = session.move
    session.port.acknowledge.return_value = "VERIFIED"
    session.port.release.return_value = {"JobId": "1"}
    start = Barrier(2)
    restart = Mock(side_effect=proofs)

    def invoke():
        start.wait(timeout=5)
        try:
            session.handover(authorized, restart)
        except ValueError as error:
            assert "already claimed" in str(error)
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(lambda _: invoke(), range(2))) == [False, True]
    assert restart.call_count == 1
    assert [x[0] for x in session.port.method_calls][-2:] == ["acknowledge", "release"]
    session.port.release.assert_called_once_with(req, "v0002", plan["target"])


def test_no_action_for_unverified_endpoint(session):
    session.profile.clear()
    session.evaluate(healthy, keep, positive())
    assert session.move is None and not session.port.move.called


def test_unavailable_quote_is_only_a_conditional_bid(session):
    from ccld_sop.capacity import Quote

    session.port.quote.side_effect = lambda req: Quote(req, None, None)
    report = positive()
    assert session.ask(healthy, report) is None
    session.pending[1].result(timeout=2)
    offer = session.ask(healthy, report)
    assert offer["candidate"] is None and offer["quote_id"]
    assert offer["ready_in_s"] == 0
    assert not session.port.readback.called and not session.port.submit.called
    submit(session)
    assert not session.port.readback.called


@pytest.mark.parametrize(
    "field,value",
    [
        ("attempt", "old"),
        ("epoch", 1),
        ("request", "another"),
        ("job", "B"),
        ("scope", "other"),
        ("from_step", 71),
        ("target", ["v0006", "v0001"]),
        ("original", ["v0002", "v0001"]),
    ],
)
def test_plan_is_bound_before_launch(session, field, value):
    authorized = approve(session)
    restart = Mock()
    with pytest.raises(ValueError, match="unauthorized"):
        session.handover(dict(authorized, **{field: value}), restart)
    restart.assert_not_called()


def test_delivery_alone_is_not_approval(session):
    offer(session)
    with pytest.raises(ValueError, match="unauthorized"):
        session.handover(plan, proofs)


@pytest.mark.parametrize("failure", ["launch", "acknowledge", "release"])
def test_uncertain_external_action_never_relaunched(session, monkeypatch, failure):
    monkeypatch.syspath_prepend(str(ROOT / ".build"))
    authorized = approve(session)
    restart = Mock(side_effect=proofs)
    session.port.acknowledge.return_value = "VERIFIED"
    operation = restart if failure == "launch" else getattr(session.port, failure)
    operation.side_effect = TimeoutError("lost response")
    with pytest.raises(TimeoutError):
        session.handover(authorized, restart)
    assert session.hold["reason"] == (
        "handover_interrupted" if failure == "launch" else "unconfirmed_completion"
    )
    assert bool(session.hold["first"]) == (failure != "launch")
    with pytest.raises(ValueError, match="on hold"):
        session.handover(authorized, restart)
    assert restart.call_count == operation.call_count == 1


def test_incomplete_marker_blocks_another_consumer(session):
    authorized = approve(session)
    marker = session.planner.root / f"handover-{session.move.request_id}.json"
    marker.touch()
    restart = Mock()
    with pytest.raises(ValueError, match="already claimed"):
        session.handover(authorized, restart)
    restart.assert_not_called()


def test_same_update_new_checkpoint_is_sent_once(session):
    req = submit(session)
    updated = dict(positive(), from_step=74, redo_now_tokens=0)
    session.evaluate(healthy, keep, updated)
    session.evaluate(healthy, keep, updated)
    assert session.port.move.call_count == 2 and session.move == req
    assert session.port.move.call_args.args[2] == Work(74, 200, 0, 50000, 100000, 3500)


def test_replayed_approval_cannot_relaunch_from_same_directory(session):
    authorized = approve(session)
    session.port.acknowledge.return_value = "VERIFIED"
    session.port.release.return_value = {"JobId": "1"}
    session.handover(authorized, proofs)
    other = Sharing(
        session.planner, session.port, "1", profile=session.profile, budget_ms=30000
    )
    try:
        other.move, other.source, other.grant = (
            session.move,
            session.source,
            session.grant,
        )
        other.approval = dict(session.approval)
        restart = Mock()
        with pytest.raises(ValueError, match="already claimed"):
            other.handover(authorized, restart)
        restart.assert_not_called()
    finally:
        other.close()
