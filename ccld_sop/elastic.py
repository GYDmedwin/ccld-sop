"""Job-side selection among checkpoint layouts supported by the training backend.

No topology is inferred from a GPU count. A profile describes one executable
partition of the same model, optimizer and global batch. Memory is the budget
after retirement, not free memory on a device still running the old worker.
"""

from dataclasses import dataclass
from math import isfinite

from .policy import Plan

Slot = tuple[str, str]  # host, device within the job's existing assignment
Group = tuple[str, tuple[int, ...]]


@dataclass(frozen=True)
class Partition:
    name: str
    slots: tuple[Slot, ...]  # indexed by NEW rank
    groups: tuple[Group, ...]
    peak_bytes: tuple[int, ...]
    load_s: float
    step_s: float
    # Expected restored model + optimizer digests, kept at the Job.
    shard_digests: tuple[str, ...]

    def fits(self, available):
        n = len(self.slots)
        if not (
            isinstance(self.name, str)
            and self.name
            and n
            and len(set(self.slots)) == n
            and len(self.peak_bytes) == n
            and all(type(b) is int and b > 0 for b in self.peak_bytes)
            and all(
                type(v) in (float, int) and isfinite(v)
                for v in (self.load_s, self.step_s)
            )
            and self.load_s >= 0
            and self.step_s > 0
        ):
            return False
        return consistent_shards(self.groups, self.shard_digests, n) and all(
            available.get(slot, 0) >= need
            for slot, need in zip(self.slots, self.peak_bytes)
        )


def consistent_shards(groups, proofs, n):
    """Check logical membership and replica state independent of placement."""
    if len(proofs) != n or not all(isinstance(x, str) and x for x in proofs):
        return False
    dp = []
    for axis, members in groups:
        if (
            axis not in ("DP", "TP", "PP")
            or not members
            or any(type(r) is not int or not 0 <= r < n for r in members)
            or tuple(sorted(set(members))) != members
        ):
            return False
        if axis == "DP":
            dp.extend(members)
            if len({proofs[r] for r in members}) != 1:
                return False
    return sorted(dp) == list(range(n)) and len(set(groups)) == len(groups)


@dataclass(frozen=True)
class Snapshot:
    attempt: str
    epoch: int
    step: int
    checkpoint_id: str  # identity of a verified, partition-independent save
    consumed_samples: int
    global_batch: int
    goal_step: int
    # Per-device readback for authorized, healthy hosts. 0 means confirmed
    # unavailable. A missing reading never justifies a smaller launch.
    usable_bytes: dict[Slot, int]
    profiles: tuple[Partition, ...]


@dataclass(frozen=True)
class ElasticPlan(Plan):
    partition: dict | None = None


def select(snapshot, *, binding, step, common, samples, original, resources):
    """Return (command, proofs), or None when the original path still applies."""
    s = snapshot
    if (
        not isinstance(s, Snapshot)
        or (s.attempt, s.epoch, s.step) != (binding["attempt"], binding["epoch"], step)
        or type(s.epoch) is not int
        or type(s.step) is not int
        or not isinstance(s.checkpoint_id, str)
        or not s.checkpoint_id
        or type(common) is not int
        or common < step
        or type(s.global_batch) is not int
        or s.global_batch <= 0
        or type(s.consumed_samples) is not int
        or s.consumed_samples < 0
        or s.consumed_samples + (common - step) * s.global_batch != samples
        or type(s.goal_step) is not int
        or s.goal_step <= common
        or not isinstance(s.usable_bytes, dict)
        or not isinstance(s.profiles, tuple)
        or not all(isinstance(p, Partition) for p in s.profiles)
        or resources.owned is None
    ):
        raise ValueError("unverified elastic checkpoint")
    eligible = (resources.ready & resources.owned) - resources.unavailable
    remaining = {slot for slot in original if slot[0] in eligible}
    if any(h not in eligible and h not in resources.unavailable for h, _ in original):
        raise ValueError("unknown host")
    if any(
        type(s.usable_bytes.get(k)) is not int or s.usable_bytes[k] < 0
        for k in remaining
    ):
        raise ValueError("unknown device")
    available = {k: s.usable_bytes[k] for k in remaining if s.usable_bytes[k]}
    if len(available) == len(original):
        return None
    choices = [p for p in s.profiles if p.fits(available)]
    if not choices:
        if len(remaining) == len(available):
            return None  # whole-host loss only, keep the existing replacement path
        raise ValueError("no compatible partition for surviving devices")
    # Work since the checkpoint will be recomputed. No new capacity is acquired.
    p = min(choices, key=lambda x: x.load_s + (s.goal_step - step) * x.step_s)
    command = dict(
        name=p.name,
        checkpoint_id=s.checkpoint_id,
        consumed_samples=s.consumed_samples,
        global_batch=s.global_batch,
        devices=[d for _, d in p.slots],
        groups=[[axis, list(ranks)] for axis, ranks in p.groups],
    )
    return tuple(h for h, _ in p.slots), command, p.shard_digests
