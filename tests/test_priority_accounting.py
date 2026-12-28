"""Unit checks for matched denominators and post-grant retained work."""

import pytest
from experiments.priority.analysis import (
    BATCH,
    FIXED,
    RIGID,
    FOLLOW,
    after_d,
    breakdown,
)


def test_work_and_elapsed_account_for_full_rate():
    a = dict(samples=110, drain_s=10, fixed_jobs_samples=100)
    b = dict(samples=115, drain_s=8, fixed_jobs_samples=100)
    decomposition = breakdown(a, b)
    assert decomposition["full_delta_timed_samples"] == 5
    effects = sum(
        decomposition[k] for k in ("full_work_effect_sps", "full_time_effect_sps")
    )
    assert effects == pytest.approx(115 / 8 - 110 / 10)
    assert all(
        -v == pytest.approx(breakdown(b, a)[k]) for k, v in decomposition.items()
    )
    with pytest.raises(AssertionError):
        breakdown(a, dict(b, fixed_jobs_samples=99))


def post_fixture(at):
    # All jobs retain one step per second except D, which begins at t=31.
    curves = {k: list(range(101)) for k in FIXED + RIGID}
    curves["d"] = [max(0, t - 30) for t in range(101)]
    return dict(
        normal=dict(
            d=dict(admitted_s=at, first_s=31, wait_s=20, pass_ack_s=42, next_key="f"),
            e=dict(arrival_s=31, source="c", admitted_s=45, wait_s=18),
        ),
        decisions=[
            dict(move="a", ordinary="d", winner="d", s=at),
            dict(move="a", ordinary="e", winner="e", s=45),
        ],
        optional=dict(changed=False, finish_s=100),
        cumulative_steps=[sum(t) for t in zip(*curves.values(), strict=True)],
        per_job_curve=curves,
    )


def test_after_d_uses_common_interval():
    a, b = post_fixture(26.9), post_fixture(27.01)
    left, right = after_d({}, a, b)
    for row in left, right:
        assert row["start_s"] == 28
        assert row["next_winners"] == "e"
        assert row["D_samples"] == 70 * BATCH
        assert row["followers_samples"] == len(FOLLOW) * 72 * BATCH
        assert row["post_D_sps"] == pytest.approx(BATCH * (13 * 72 + 70) / 72)
    b["decisions"][0]["winner"] = "a"
    with pytest.raises(AssertionError):
        after_d({}, a, b)
