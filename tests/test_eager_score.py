"""Confirm the original observation pass completes even when dispatch occurs inside it."""

import pytest

from experiments.job_gate.eager_score import dispatch
from tests.test_urgent_score import capture


def timed(mode="eager", early=True, controlled=True):
    rows, _, request, approved, command, wc = capture(mode, controlled)
    listen, tick, _, collect, relay, events, evaluate, publish, *other = rows
    listen.update(at="events" if early else "idle", served_early=early)
    if not controlled:
        request = 121
        listen.update(ready=189, begin=189)
    parts = [collect, relay, events]
    if mode == "eager":
        parts.append(dict(events, phase="priority", begin=123, end=210 if early else 125))
        evaluate["begin"] = parts[-1]["end"]
        if early:
            evaluate.update(end=230)
            publish.update(begin=230, end=240)
            tick.update(end=241)
            listen.update(accept=listen["ready"] + 1)  # A read may lag accept.
    return [listen, *parts, evaluate, publish, tick, *other], mode, request, approved, command, wc


@pytest.mark.parametrize("controlled", [False, True])
@pytest.mark.parametrize("mode,early", [("urgent", False), ("eager", True), ("eager", False)])
def test_dispatch_site_and_arrival_are_independent(mode, early, controlled):
    metrics, d = dispatch(*timed(mode, early, controlled))
    assert d["at_request"] == ("idle" if controlled else "events")
    assert d["served_early"] is early
    assert metrics["priority_overlap_ms"] == pytest.approx(
        (69 if early else 2 if mode == "eager" else 0) / 1e6
    )
    check_is_idle = not controlled and mode == "eager" and not early
    assert metrics["idle_check_us"] == (0.002 if check_is_idle else 0)
    assert metrics["evaluate_overlap_ms"] == 0 if early else metrics["evaluate_overlap_ms"] > 0


def test_only_controlled_extra_tick_contains_a_check():
    rows, *args = timed()
    # The normal pass has already run before socket readiness.
    before = [
        dict(t, begin=t["begin"] - 100, end=t["end"] - 100)
        for t in timed("urgent", False)[0][1:7]
    ]
    _, d = dispatch(before + rows, *args)
    assert d["idle_checks"] == 0 and d["served_early"]
    rows, *args = timed(controlled=False)
    with pytest.raises(AssertionError, match="missing or reordered"):
        dispatch(before + rows, *args)


@pytest.mark.parametrize("approved", [199, 205, 405])
def test_receiver_approval_can_precede_or_follow_listener_stamp(approved):
    rows, mode, request, _, command, wc = timed()
    m, _ = dispatch(rows, mode, request, approved, command, wc)
    assert m["listener_finish_ms"] == (205 - request) / 1e6
    assert m["finish_to_approved_ms"] == (approved - 205) / 1e6
    assert m["listener_finish_ms"] + m["finish_to_approved_ms"] == pytest.approx(
        (approved - request) / 1e6
    )


@pytest.mark.parametrize(
    "stage,change",
    [
        ("listen", {"at": "idle"}),
        ("listen", {"served_early": 1}),
        ("listen", {"at": "idle", "served_early": False}),
        ("listen", {"end": 211}),
        ("listen", {"ready": 113, "begin": 113}),
        ("priority", {"begin": 122}),
        ("priority", {"thread": 9}),
        ("evaluate", {"begin": 202}),
        ("publish", {"end": 242}),
        ("tick", {"end": 237}),
    ],
)
def test_service_must_be_bounded_by_events_and_resumed_evaluation(stage, change):
    rows, *args = timed()
    next(t for t in rows if t["phase"] == stage).update(change)
    with pytest.raises((AssertionError, ValueError)):
        dispatch(rows, *args)


@pytest.mark.parametrize("stage", ["priority", "evaluate", "publish", "events"])
def test_incomplete_observation_is_not_a_speedup(stage):
    rows, *args = timed()
    with pytest.raises(AssertionError):
        dispatch([t for t in rows if t["phase"] != stage], *args)
