from itertools import product
import pytest

from experiments.equal.config import SCENES, inputs, lane
from experiments.equal.trigger import publish


def test_counterbalanced():
    cases = [n for k in range(4) for n in lane(k)]
    assert len(set(cases)) == len(cases) == 24
    expected = set(product(SCENES, "IED", (1, 2)))
    assert expected == {
        (c["scene"], c["policy"], c["block"]) for c in map(inputs, cases)
    }
    for name in SCENES:
        arm = [inputs(f"{name}-{p}-1") for p in "IED"]
        assert (
            len({str({k: v for k, v in d.items() if k != "policy"}) for d in arm}) == 1
        )
        seq = [
            [
                inputs(n)["policy"]
                for n in cases
                if n.startswith(name + "-") and n.endswith(str(b))
            ]
            for b in (1, 2)
        ]
        assert seq[0] == seq[1][::-1]


def test_publication_events():
    for policy in "IED":
        assert publish(policy, None, (73, 72))
        assert not publish(policy, (73, 72), (73, 72))
    assert [publish(p, (73, 72), (89, 72)) for p in "IED"] == [False, False, True]
    assert [publish(p, (89, 72), (89, 88)) for p in "IED"] == [False, True, True]
    with pytest.raises(ValueError):
        publish("none", None, (73, 72))


def test_rate_policy_orders_and_estimates():
    from experiments.equal.strong import lane as rate_lane
    from experiments.equal.rate import due, reprice
    from ccld_sop.opportunity import Work

    cases = [n for i in range(4) for n in rate_lane(i)]
    assert len(cases) == len(set(cases)) == 16
    for s in SCENES:
        orders = [
            [
                x.split("-")[1]
                for x in cases
                if x.startswith(s + "-") and x.endswith("-" + str(b))
            ]
            for b in (1, 2)
        ]
        assert sorted(orders[0]) == ["D", "R"] and orders[0] == orders[1][::-1]
    initial = Work(73, 215, 1, 56000, 156000, 3000, 45000, 156000, 2000)
    streams = {
        r: {n: {"mono": (n * 1000000 * (100 + 4 * r) + 10**12 * r)} for n in (73, 89)}
        for r in (0, 1)
    }
    assert due(None, 73, 72)
    assert not due((73, 72), 88, 72)
    assert due((73, 72), 80, 80)
    assert due((73, 72), 89, 72)
    assert reprice(initial, 89, 72, streams) == Work(
        89, 199, 17, 56000, 104000, 3000, 45000, 104000, 2000
    )
    assert reprice(initial, 89, 72, {}) is None
    with pytest.raises(ValueError):
        reprice(initial, 89, 96, streams)
