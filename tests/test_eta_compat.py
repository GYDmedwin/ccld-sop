"""The joint arm logs a counterfactual, never a change of policy."""

import pytest

from experiments.eta.verify import choices


FORECAST = (
    "SOP_ASYNC forecast ms=1000 node=v0010 mode=0 next=none source=none "
    "eta=0 move_later=0 work_later=0 baseline=5 chosen=5\n"
)
ORDERS = (
    "SOP_ASYNC orders ms=1000 node=v0010 mode=0 next=none source=none eta=0 "
    "cycle=800 wait_d=2900 wait_a=5800 move_ms=14000 stay_ms=24000 "
    "ordinary_ms=5000 a_first=14000 d_first=19800 baseline=5 chosen=5\n"
)


def audit(record, arm="joint"):
    ctrl = (
        "SOP_ASYNC state node=v0010 before=NORMAL after=SUSPECT\n"
        "SOP_ASYNC return_clock node=v0010 event=start ms=100\n"
        "SOP_ASYNC state node=v0010 before=SUSPECT after=CHECKING\n"
        "SOP_ASYNC state node=v0010 before=CHECKING after=READY\n"
        "SOP_ASYNC return_clock node=v0010 event=pass ms=900\n"
        "SOP_ASYNC price job=3 request=req ms=1000 basis_ms=1000 step=10 "
        "left=120 redo=0 fast_us=100000 stay_us=200000 pause=2000\n"
        f"{record}"
        "SOP_ASYNC compare ms=1000 node=v0010 ready=2 guard=1 window=12000 "
        "move=3 gain=40 ordinary=5 work=40 winner=5\n"
        "SOP_ASYNC lend ms=1000 job=5 node=v0010\n"
    )
    work = dict(
        update=10,
        remaining=120,
        replay=0,
        fast_us=100000,
        stay_us=200000,
        pause_ms=2000,
    )
    log = [dict(event="move", source="v0002", request={"request_id": "req"}, work=work)]
    (result,) = choices(
        arm,
        ctrl,
        {"a": "3", "d": "5"},
        dict(boot_ms=1000, ordinary_us=100000),
        log,
        dict(arrivals={"d": [0, 40]}),
        0,
        {"d": 0},
    )
    return result


def test_same_baseline_despite_faster_projected_order():
    old, current = audit(FORECAST), audit(ORDERS)
    assert old["winner"] == current["winner"] == "d"
    assert current["predicted"] == "a" and "eta_ms" not in current
    assert audit(FORECAST.replace("mode=0", "mode=1"), "eta")["winner"] == "d"


@pytest.mark.parametrize(
    "record",
    [
        FORECAST.replace("move_later=0", "move_later=1"),
        ORDERS.replace("mode=0", "mode=2"),
        ORDERS.replace("wait_a=5800", "wait_a=5801"),
        ORDERS.replace("chosen=5", "chosen=3"),
        FORECAST + ORDERS,
    ],
)
def test_reject_wrong_or_mixed_audit(record):
    with pytest.raises(AssertionError):
        audit(record)
