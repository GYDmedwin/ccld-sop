"""Job-local feasibility only. No imports from the launcher, CM, or Slurm."""

from dataclasses import dataclass
from enum import Enum


class Action(str, Enum):
    CONTINUE = "CONTINUE"
    RESTART = "RESTART_SAME"
    REPLACE = "REPLACE"
    SHRINK = "SHRINK"
    WAIT = "WAIT"


@dataclass(frozen=True)
class Resources:
    # Positive, scoped checks. An unobserved host is neither healthy nor failed.
    ready: frozenset[str] = frozenset()
    unavailable: frozenset[str] = frozenset()
    # Only authorized, compatible, unloaned spares, in the allocator's order.
    spares: tuple[str, ...] = ()
    # A change of ownership can have the same local cost as a failed check.
    # Only the latter is evidence for a site inspection.
    owned: frozenset[str] | None = None
    check_failed: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Evidence:
    hosts: tuple[str, ...]  # indexed by global rank
    common_update: int | None
    interrupted: bool = False  # supervisor or independently confirmed loss of progress
    checkpoint: int | None = None
    replay_from: int | None = None  # only from a validated single-DP survivor proof
    conflict: bool = False
    awaiting_progress: bool = False
    retry_through: int | None = None  # effective update before the last same-host restart


@dataclass(frozen=True)
class Plan:
    action: Action
    reason: str
    target: tuple[str, ...] = ()
    scope: str = "none"
    from_step: int | None = None  # last saved or verified step, not the next update
    missing_nodes: int = 0


def decide(facts: Evidence, resources: Resources = Resources()) -> Plan:
    if facts.conflict or not facts.hosts or not all(facts.hosts):
        return Plan(Action.WAIT, "incomplete_or_inconsistent_identity")
    active = set(facts.hosts)
    lost = [h for h in dict.fromkeys(facts.hosts) if h in resources.unavailable]
    if not lost and not facts.interrupted:
        if facts.awaiting_progress or not facts.common_update:
            return Plan(Action.WAIT, "awaiting_common_update")
        return Plan(Action.CONTINUE, "progress_confirmed", facts.hosts, "live")

    # The recovery point and the destination are independent decisions.
    if lost and len(lost) == 1 and facts.replay_from is not None:
        scope, step = "pilot_dp_group", facts.replay_from
    else:
        scope, step = "whole_job", facts.checkpoint
    if type(step) is not int or step < 0:
        return Plan(Action.WAIT, "no_recovery_point")
    if (
        resources.ready & resources.unavailable
        or not (active - set(lost)) <= resources.ready
    ):
        return Plan(Action.WAIT, "verify_original_hosts")
    if not lost:
        # Loading a checkpoint and replaying old work proves the launcher works.
        # Only new effective work earns another unchanged retry.
        if facts.retry_through is not None and (
            facts.common_update is None or facts.common_update <= facts.retry_through
        ):
            return Plan(Action.WAIT, "retry_no_progress")
        return Plan(
            Action.RESTART, "original_hosts_rechecked", facts.hosts, scope, step
        )
    available = [
        h
        for h in dict.fromkeys(resources.spares)
        if h and h not in active and h in resources.ready
    ]
    if len(available) < len(lost):
        return Plan(
            Action.WAIT, "no_authorized_spare", missing_nodes=len(lost) - len(available)
        )
    changes = dict(zip(lost, available))
    return Plan(
        Action.REPLACE,
        "original_capacity_lost",
        tuple(changes.get(h, h) for h in facts.hosts),
        scope,
        step,
    )
