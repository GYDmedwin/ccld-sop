"""A node can be granted inside a PASS callback, before the caller sees its ACK."""

import pytest

from experiments.eta_stream.verify import MS, cycles


@pytest.fixture
def trace():
    ctrl = [
        "state node=v0009 before=NORMAL after=IN_USE reason=dedicated owner=2",
        "state node=v0010 before=NORMAL after=CHECKING reason=CHECK",
        "state node=v0010 before=CHECKING after=READY reason=PASS",
    ]
    ids = dict(c="2", b="4", e="8")
    w = dict(
        ids=ids,
        normal={k: dict(node="v0009") for k in ("b", "e")},
        hard={},
        returns=3,
        decisions=[],
    )
    events = []
    grants = {}
    for i, key in enumerate(("b", "e", None), 1):
        t = 100 * i
        prior = "LENT" if i > 1 else "IN_USE"
        why = "ordinary_finished" if i > 1 else "released_needs_check"
        ctrl.extend(
            [
                f"state node=v0009 before={prior} after=SUSPECT reason={why}",
                "state node=v0009 before=SUSPECT after=CHECKING reason=CHECK",
                f"review node=v0009 expected_ms=10 due_ms={t+10}",
                "state node=v0009 before=CHECKING after=READY reason=PASS",
            ]
        )
        for event, offset in (("check", 1), ("test", 11), ("pass_ack", 13)):
            events.append(
                dict(
                    event=event,
                    generation=t,
                    mono=(t + offset) * MS,
                    node="v0009",
                    delay=10,
                    result="PASS",
                )
            )
        if key:
            ctrl.append(
                f"state node=v0009 before=READY after=LENT owner={ids[key]} reason=ordinary"
            )
            w["decisions"].append(dict(winner=key, node="v0009"))
            grants[key] = t + 12
            events.append(dict(event="complete_ack", key=key, mono=(t + 60) * MS))
    return (
        events,
        "".join("SOP_ASYNC " + line + "\n" for line in ctrl),
        0,
        w,
        grants,
        [],
    )


def test_one_host_multiple_generations(trace):
    before, first, last = cycles(*trace)
    assert before["owner"] == "c_lend" and before["next_key"] == "b"
    assert first["owner"] == "b" and first["next_key"] == "e"
    assert first["test_s"] < first["next_grant_s"] < first["pass_ack_s"]
    assert trace[3]["normal"]["e"]["source_generation"] == first["generation"]
    assert last["next_key"] is None and last["next_grant_s"] is None


@pytest.mark.parametrize("error", ["early", "stale", "missing", "host", "late_release"])
def test_reject_bad_reuse_evidence(trace, error):
    events, _, _, w, grants, _ = trace
    if error == "early":
        grants["e"] = 210
    elif error == "stale":
        events[-1]["generation"] = 200
    elif error == "missing":
        events.pop()
    elif error == "host":
        w["decisions"][1]["node"] = "v0010"
    elif error == "late_release":
        events[3]["mono"] = 203 * MS
    with pytest.raises(AssertionError):
        cycles(*trace)


def test_later_ordinary_contender_keeps_its_own_identity():
    from experiments.eta_live.verify import estimate

    prefix = (
        "SOP_ASYNC state node=v0009 before=NORMAL after=SUSPECT\n"
        "SOP_ASYNC return_clock node=v0009 event=start ms=100\n"
        "SOP_ASYNC state node=v0009 before=SUSPECT after=CHECKING\n"
        "SOP_ASYNC state node=v0009 before=CHECKING after=READY\n"
        "SOP_ASYNC return_clock node=v0009 event=pass ms=14100\n"
        "SOP_ASYNC price job=3 request=req ms=14100 basis_ms=14100 step=280 "
        "left=80 redo=0 fast_us=45000 stay_us=153000 pause=3600\n"
    )
    chosen, row = estimate(
        prefix,
        14100,
        "v0009",
        dict(ordinary_us=85000, boot_ms=3100),
        48,
        "v0002",
        60000,
        "a",
        ordinary_key="e",
    )
    assert row["d_first"] < row["a_first"] and chosen == "e"
