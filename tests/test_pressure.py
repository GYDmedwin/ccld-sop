from random import Random

import pytest

from adapters.metastack.pressure import DemandWindow, report
from experiments.q34.trace import DAY, old, spans, timeline, snapshots
from experiments.q34.backtest import forecast, service, quantile
from tools.controller_fixture import compile_controller


def test_historical_order_and_window_edges():
    h = DemandWindow(10)
    assert h.histogram(0) == [0]
    assert h.need(1, "held") == 1
    assert h.need(2, "miss") == 2
    h.restore(2, "miss")
    assert h.histogram(11) == [1, 1]
    # The event aged out of the lookback. Its demand still consumes capacity.
    assert h.histogram(12) == [0, 1]
    assert h.need(12, "also") == 2
    assert h.histogram(13) == [0, 1]
    with pytest.raises(ValueError):
        h.need(13, "held")
    with pytest.raises(ValueError):
        h.histogram(3)
    h.restore(13, "held")
    h.restore(14, "also")
    assert h.histogram(23) == [0]


def test_future_edits_do_not_change_earlier_forecasts():
    a = [(DAY, 3 * DAY), (DAY, DAY * 4), (DAY * 3, DAY * 5)]
    b = [(DAY, 6 * DAY), (DAY, DAY * 5), (DAY * 3, DAY * 7)]
    before = list(timeline(None, periods=a, end=5))
    after = list(timeline(None, periods=b, end=5))
    assert before[:3] == after[:3]
    assert before[1][1] == [0] and before[2][1] == [1, 1]
    # A return exactly at day 3 precedes the new request.
    assert before[3][1] == after[3][1] and before[3][2:] == (1, [(DAY * 3, 2)])
    assert after[3][2:] == (2, [(DAY * 3, 3)])


@pytest.mark.parametrize("hours", [1, 6, 24, 168, None])
def test_all_events_against_prefix_oracle(hours):
    events = spans()
    expected = []
    for i, (t, _) in enumerate(events):
        expected.append(
            (
                t,
                1
                + sum(
                    1
                    for a, b in events[:i]
                    if t < b and (hours is None or t < a + hours * old.HOUR)
                ),
            )
        )
    rows = list(timeline(hours, periods=events))
    assert [x for _, _, _, events_today in rows for x in events_today] == expected
    assert len(expected) == 297
    for day, bins, _, _ in rows:
        depths = [k for t, k in expected if (day - 30) * DAY <= t < day * DAY]
        assert bins == [depths.count(k) for k in range(1, max(depths, default=1) + 1)]


def test_compiled_controller_matches_order_statistics(tmp_path):
    rng = Random(345)
    sample = [
        (i, [rng.randrange(100) for _ in range(rng.randrange(1, 25))], 0, [])
        for i in range(1, 97)
    ]
    sample.extend(
        [(97, [0], 0, []), (98, [0] * 127 + [9_999_999], 0, []), (99, [99, 1], 0, [])]
    )
    exe = compile_controller(tmp_path, "q34")
    for goal in (1, 9500, 9900, 10000):
        values = forecast(exe, sample, goal)
        assert values[97] == values[98] == 128
    assert quantile([99, 1]) == 1 and quantile([98, 2]) == 2
    assert snapshots() == {"262": [19], "263": [19, 1]}


def test_no_reclaim_and_no_hidden_failures():
    targets = {d: (1 if d == 175 else 2) for d in range(175, 349)}
    events = [(176 * DAY + 1, 177 * DAY), (176 * DAY + 2, 177 * DAY)]
    short = service(events, 2, targets, 1)
    long = service(events, 2, targets, 3)
    assert short[1]["hits"] == 2 and not short[1]["owed"]
    assert long[1]["hits"] == 1 and long[1]["arrivals"] == 2
    assert long[1]["owed"] == 1 and long[1]["on_loan"] == 1


@pytest.mark.parametrize(
    "rev,bins,goal",
    [
        (0, [1], 10000),
        (1, [-1], 9900),
        (2, [1] * 129, 10),
        (3, [1], 0),
        (4, [], 10000),
        (4, [1.2], 9900),
    ],
)
def test_invalid_snapshot(rev, bins, goal):
    with pytest.raises(ValueError):
        report(rev, bins, goal)
