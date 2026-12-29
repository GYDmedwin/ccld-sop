"""Job-local evidence for returning a reduced group to its original layout."""

from dataclasses import dataclass
from math import isfinite
from statistics import median
from typing import Callable

from ccld_sop.benefit import Forecast, Rates
from ccld_sop.elastic import consistent_shards
from .checkpoints import distinct


@dataclass(frozen=True)
class ReturnToSize:
    """An optional move may replace one host, preserving the original slot order.

    The backend reads a committed checkpoint in the original coordinates.
    It returns (checkpoint_id, sample cursor, per-rank restored state digests).
    No job-local evidence can provide a grant.
    """

    attempt: str
    epoch: int
    original: tuple  # ordered (host, device) slots before shrinking
    groups: tuple
    excluded: tuple  # original (host, device) with a confirmed failure
    batch: int
    sequence: int
    baseline: tuple  # warm, full-size per-update durations
    read: Callable
    window: int = 8

    @property
    def source(self):
        return self.excluded[0]

    def warm(self, view):
        return bool(
            view.loaded
            and view.steps
            and view.steps.common
            and view.steps.common >= view.loaded + 1 + 2 * self.window
        )

    def measure(self, inbox, durations):
        steps = inbox.view.steps
        start = inbox.view.loaded
        hosts = tuple(inbox.view.instances[r]["host"] for r in range(inbox.view.world))
        devices = tuple(
            str(inbox.view.instances[r]["device"]) for r in range(len(hosts))
        )
        if (
            inbox.binding != dict(attempt=self.attempt, epoch=self.epoch)
            or not start
            or not steps
            or steps.issue
            or inbox.skipped
            or steps.common != steps.updated
            or steps.samples != steps.common * self.batch
            or self.batch <= 0
            or self.sequence <= 0
            or self.window < 1
            or self.excluded not in self.original
            or self.excluded in zip(hosts, devices)
            or distinct(hosts) != distinct(h for h, _ in self.original)
            or not set(zip(hosts, devices)) < set(self.original)
        ):
            raise ValueError("unconfirmed reduced group")
        # Exclude the first (cold) update and use complete windows only.
        n = self.window
        end = start + 1 + ((steps.common - start - 1) // n) * n
        if end < start + 1 + 2 * n or len(self.baseline) < 2 * n:
            raise ValueError("waiting for warm measurements")

        def windows(values):
            if any(
                type(x) not in (int, float) or not isfinite(x) or x <= 0 for x in values
            ):
                raise ValueError("invalid training duration")
            return [
                sum(values[i : i + n]) / n for i in range(0, len(values) - n + 1, n)
            ]

        a = windows(self.baseline)
        b = windows([durations[i] for i in range(end - 2 * n + 1, end + 1)])
        unit = self.batch * self.sequence
        rates = Rates(unit / median(a), unit / median(b), unit / min(b))
        return (
            rates,
            self.sequence,
            unit,
            (end - 2 * n + 1, end),
            Forecast(len(a), rates.before, unit / max(a)),
        )

    def partition(self, planner, target, step):
        """Re-read the same checkpoint before and after retiring the reduced group."""
        if (
            not target
            or target in {h for h, _ in self.original}
            or planner.inbox.binding != dict(attempt=self.attempt, epoch=self.epoch)
            or planner.view.candidate() != step
        ):
            raise ValueError("stale return")
        slots = tuple((target if h == self.source else h, d) for h, d in self.original)
        identity, cursor, proofs = self.read(step)
        # Original layout on an equivalent, fully checked whole-host allocation.
        if (
            not identity
            or cursor != self.batch * step
            or len(set(slots)) != len(slots)
            or not consistent_shards(self.groups, proofs, len(slots))
        ):
            raise ValueError("incomplete original shards")
        command = dict(
            name="original",
            checkpoint_id=identity,
            consumed_samples=cursor,
            global_batch=self.batch,
            devices=[d for _, d in slots],
            groups=[[a, list(rs)] for a, rs in self.groups],
        )
        return tuple(h for h, _ in slots), command, tuple(proofs)
