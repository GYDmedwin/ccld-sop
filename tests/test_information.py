"""Decision-specific summaries, without changing the messages on the wire."""

from itertools import product
from experiments.information.verify import (
    H,
    Quote,
    native_check,
    project,
    project_window,
    receipts,
    contests,
    subwindows,
    summarize,
)
from experiments.q32.verify import incremental_steps


def test_same_count_different_continuation():
    result = receipts()
    assert result["transitions"] == 256 * 8
    assert all(row["common_after"] == [10, 9] for row in result["twins"])


def test_rolling_and_shorter_window_summaries():
    quotes = [
        Quote(*entry)
        for entry in product(
            (1, 40, 1000),
            (0, 8, 77),
            (45000, 80000),
            (100000, 157591),
            (0, 3100, 12001),
        )
    ]
    assert native_check(quotes) == len(quotes) * (H + 1)
    for q in quotes:
        for age, window in product(
            (0, 99, 100, 157, 158, 2000, 6478, 31000), (0, 1, 3100, 3500, 9999, H)
        ):
            expected = incremental_steps(window, age, 0, vars(q))
            assert project_window(q.variable_summary(), age, window) == expected
            if window == H:
                assert project(q.summary(), age) == expected


def test_scalar_is_insufficient_and_horizon_matters():
    a = Quote(120, 0, 100000, 200000, 2000)
    b = Quote(120, 0, 100000, 300000, 4000)
    c = Quote(120, 0, 80000, 200000, 4000)
    assert a.summary()[0] == b.summary()[0] == 40
    assert project(a.summary(), 3000) == 25 < 27 < project(b.summary(), 3000) == 30
    assert a.summary() == c.summary()
    later = [project_window(q.variable_summary(), 2000, 10000) for q in (a, c)]
    assert later == [20, 15]
    assert [40 + 77 > 100 + x for x in later] == [False, True]
    assert (
        a.variable_summary() == Quote(120, 5, 100000, 200000, 1500).variable_summary()
    )


def test_paired_archive_is_fixed_before_scoring():
    rows, prices = contests()
    assert len(prices) == 537
    result = summarize(rows)
    assert result["comparisons"] == 27
    assert result["reference_move_wins"] == 16
    assert result["first_static"]["move_wins"] == 27
    assert result["first_static"]["winner_changes"] == 11
    assert result["first_aged"]["move_wins"] == 7
    assert result["first_aged"]["winner_changes"] == 9
    assert result["latest_static"] == dict(
        move_wins=16, winner_changes=0, score_changes=22
    )
    assert result["latest_aged"] == dict(
        move_wins=16, winner_changes=0, score_changes=0
    )
    for row in rows:
        lead = row["latest_static"] - row["ordinary"]
        loss = row["latest_static"] - row["actual_gain"]
        assert loss >= 0 and not (0 < lead <= loss)
    assert len(subwindows()) == 12
