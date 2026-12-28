"""The primary comparison must preserve work, clock and baseline semantics."""

from experiments.e0.config import ARMS, WAVES, inputs
from experiments.e0.verify import ledger, paired, winner, SEC


def test_fixed_window_uses_surviving_commit_time():
    # The old generation's last update at 35s was undone. Its replacement
    # at +37s only counts from then on. The validator supplies the lineage.
    start = 50 * SEC
    retained = {
        "a": [start + i * SEC for i in (-1, 0, 4, 5, 37)],
        "h": [start + 36 * SEC],
    }
    assert ledger(retained, start, 36) == {"a": 2, "h": 1}
    assert ledger(retained, start, 37) == {"a": 3, "h": 1}


def test_request_order_and_marginal_gain_can_disagree_in_either_direction():
    for created, submitted, gain, work, baseline, coordinated in [
        (2, 1, 100, 20, "d", "a"),
        (1, 2, 20, 100, "a", "d"),
        (1, 1, 30, 30, "d", "d"),
        (1, 2, 0, 1, "a", "d"),
    ]:
        r = dict(created=str(created), submitted=str(submitted), move="a", ordinary="d")
        for arm in ARMS:
            assert winner(arm, r, gain, work) == (
                baseline if arm == "local" else coordinated
            )


def test_independent_obeys_eligibility_and_ignores_gain_values():
    for gain in (0, 9999):
        for move, ordinary, pick in [("a", "0", "a"), ("0", "d", "d"), ("a", "d", "d")]:
            r = dict(move=move, ordinary=ordinary, submitted="1", created="3")
            assert winner("local", r, gain, 5) == pick


def test_same_arrival_script_in_all_arms():
    for i, scene in enumerate(WAVES):
        cfg = inputs(f"w{i}", {})
        assert not set(cfg) & {"after_first", "winner", "arm", "guard"}
        assert cfg["faults"] == scene["faults"]
        assert cfg["window_s"] == 36 and cfg["private"]
        assert set(cfg["arrivals"]) == {"b", "d"}


def test_pooled_delta_is_sum_of_job_deltas():
    def arm(a, b):
        return dict(seconds=36, steps=a + b, steps_by_job=dict(a=a, b=b, h=0, c=0, d=0))

    x = paired(dict(local=arm(90, 10), joint=arm(108, 4), live=arm(111, 3)))
    assert x["joint_vs_local"]["percent"] == 12
    assert x["joint_vs_local"]["delta_samples_s"] == 2
    assert x["live_vs_joint"]["net_steps"] == 2
