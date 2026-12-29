"""Job-side choice, with a synthetic inventory and backend-supported profiles."""

from dataclasses import replace

import pytest

from ccld_sop.elastic import Partition, Snapshot, select
from ccld_sop.policy import Resources

SLOTS = (("a", "0"), ("a", "1"), ("b", "0"), ("b", "1"))
RESOURCES = Resources(ready=frozenset("ab"), owned=frozenset("ab"))


def tp(slots, load_s=1, step_s=1):
    width = len(slots)
    groups = (("TP", tuple(range(width))),) + tuple(("DP", (r,)) for r in range(width))
    return Partition(
        f"tp{width}",
        slots,
        groups,
        (10,) * width,
        load_s,
        step_s,
        tuple(f"digest{r}" for r in range(width)),
    )


FAST = tp((SLOTS[0], SLOTS[1], SLOTS[3]), load_s=10, step_s=1)
SMALL = tp(SLOTS[:2], load_s=1, step_s=2)
BASE = Snapshot(
    "run", 0, 2, "save-2", 16, 8, 50, dict(zip(SLOTS, (10, 20, 0, 10))), (SMALL, FAST)
)


def choose(evidence, resources=RESOURCES):
    return select(
        evidence,
        binding=dict(attempt="run", epoch=0),
        step=2,
        common=3,
        samples=24,
        original=SLOTS,
        resources=resources,
    )


def test_restart_time_and_repeated_work_are_charged_to_the_layout():
    assert choose(BASE)[1]["name"] == "tp3"
    assert choose(replace(BASE, goal_step=5))[1]["name"] == "tp2"
    # At goal=12 the ten steps from save 2 break the tie at nine remaining steps.
    assert choose(replace(BASE, goal_step=12))[1]["name"] == "tp3"
    assert (
        choose(replace(BASE, usable_bytes=dict(zip(SLOTS, (10, 10, 0, 9)))))[1]["name"]
        == "tp2"
    )
    assert choose(replace(BASE, usable_bytes=dict.fromkeys(SLOTS, 10))) is None


def test_known_host_loss_can_use_survivors_or_defer_to_host_replacement():
    lost = Resources(
        ready=frozenset("a"), owned=frozenset("a"), unavailable=frozenset("b")
    )
    assert choose(BASE, lost)[0] == ("a", "a")
    assert choose(replace(BASE, profiles=(FAST,)), lost) is None


@pytest.mark.parametrize(
    "change",
    [
        dict(attempt="yesterday"),
        dict(epoch=1),
        dict(step=1),
        dict(checkpoint_id=""),
        dict(global_batch=4),
        dict(consumed_samples=8),
        dict(goal_step=2),
        dict(usable_bytes=None),
        dict(usable_bytes=dict.fromkeys(SLOTS[:3], 12)),
        dict(profiles=()),
        dict(profiles=(None,)),
    ],
)
def test_incomplete_observations_do_not_certify_a_restart(change):
    with pytest.raises(ValueError):
        choose(replace(BASE, **change))


@pytest.mark.parametrize(
    "change",
    [
        dict(slots=SLOTS[:3]),
        dict(slots=(SLOTS[0], SLOTS[0], SLOTS[3])),
        dict(slots=(SLOTS[0], SLOTS[1], ("spare", "1"))),
        dict(peak_bytes=(100, 10, 10)),
        dict(step_s=float("nan")),
        dict(load_s=-1),
        dict(shard_digests=("", "", "")),
        dict(groups=(("DP", (0, 1, 2)),)),
        dict(groups=(("DP", (0,)),)),
        dict(groups=FAST.groups + (("TP", (2, 3)),)),
    ],
)
def test_unusable_partition_does_not_block_the_next_supported_one(change):
    # Even a device offered by the provider may be outside this execution.
    s = replace(
        BASE,
        profiles=(replace(FAST, **change), SMALL),
        usable_bytes={**BASE.usable_bytes, ("spare", "1"): 100},
    )
    assert choose(s)[1]["name"] == "tp2"
