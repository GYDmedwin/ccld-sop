"""Aggregation checks independent of the training archive."""

import pytest
from experiments.eta_stream.analysis import (
    FIXED,
    FOLLOW,
    ORDINARY,
    RIGID,
    compare,
    percentile,
    rates,
    tradeoff,
)


def run(*, finish_a=30, lag=10, length=110, hard_work=15):
    normal = {}
    for k in ORDINARY:
        normal[k] = dict(
            arrival_s=4,
            admitted_s=lag,
            native_s=lag + 1,
            first_s=lag + 4,
            wait_s=lag,
            finish_s=lag + 9,
            started_by_window=True,
            finished_by_window=True,
        )
    hard = {k: dict(gap_s=8, offer_wait_ms=100) for k in RIGID}
    steps = {k: 10 for k in FIXED} | {k: hard_work for k in RIGID}
    total_steps = steps | {"m": 15}
    normal["m"].update(finish_s=length, finished_by_window=False)
    return dict(
        normal=normal,
        hard=hard,
        steps=steps,
        total_steps=total_steps,
        cumulative_steps=[0] * 30
        + [sum(steps.values())] * (length - 30)
        + [sum(total_steps.values())],
        optional=dict(finish_s=finish_a),
        last_update_s=length,
        drained_s=length + 5,
    )


def test_shared_work_does_not_disappear_in_aggregation():
    a = run()
    b = run(hard_work=20, length=130)
    s = rates([a, b])
    assert s["samples"] == s["time_limited_samples"] + s["fixed_jobs_samples"]
    assert s["full_last_sps"] == pytest.approx(s["samples"] / 240)
    assert s["full_drain_sps"] == pytest.approx(s["samples"] / 250)
    assert s["followers_n"] == 2 * len(FOLLOW)
    assert s["ordinary_n"] == 2 * len(ORDINARY)
    assert s["followers_unfinished_100"] == 2
    assert s["followers_grant_s"] == 6 and s["followers_first_mean_s"] == 10
    assert percentile(list(range(1, 33))) == 31
    assert compare(a, b)["delta_steps_Z"] == 5
    b["total_steps"]["d"] += 1
    b["cumulative_steps"][-1] += 1
    with pytest.raises(AssertionError):
        compare(a, b)


def test_weights_only_describe_observed_tradeoffs():
    a = run()
    b = run(finish_a=24, lag=11)
    t = tradeoff([a], [b])
    assert t["improved"] == 1 and t["delayed"] == 9
    assert t["equal_total_delta_s"] == 3
    assert t["by_width_total_delta_node_s"] == -3
    assert t["A_relative_weight_at_tie"] == 1.5
    assert tradeoff([a], [a])["A_relative_weight_at_tie"] is None
