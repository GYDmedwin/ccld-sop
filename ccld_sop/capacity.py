"""Job-local demand and the replaceable cluster port. No CM or Slurm imports."""

from dataclasses import dataclass
from typing import Protocol
from math import isfinite
from .policy import Action, Plan


@dataclass(frozen=True)
class Request:
    job_id: str
    attempt: str
    epoch: int
    request_id: str
    update: int
    minimum: int
    target: int
    # Ordered, retained, distinct hosts. The pilot uses whole homogeneous nodes.
    retained: tuple[str, ...]

    def __post_init__(self):
        if not (
            self.job_id
            and self.attempt
            and self.request_id
            and self.retained
            and all(self.retained)
            and len(set(self.retained)) == len(self.retained)
            and all(
                type(x) is int and x >= 0
                for x in (self.epoch, self.update, self.minimum, self.target)
            )
            and self.minimum <= self.target
            and self.target
        ):
            raise ValueError("invalid resource request")


@dataclass(frozen=True)
class Quote:
    request: Request
    candidate: str | None
    ready_in_s: float | None

    def __post_init__(self):
        eta = self.ready_in_s
        if (eta is None) != (self.candidate is None) or (
            eta is not None
            and (
                not self.candidate
                or self.candidate in self.request.retained
                or type(eta) not in (int, float)
                or not isfinite(eta)
                or eta < 0
            )
        ):
            raise ValueError("invalid quote")


class CapacityPort(Protocol):
    def refer(
        self, name: str, owned: frozenset[str], ticket: str, finding: dict | None = None
    ) -> str: ...
    def disposition(self, name: str, ticket: str) -> str: ...
    def quote(self, request: Request) -> Quote: ...
    def submit(self, request: Request, budget_ms: int) -> None: ...
    def withdraw_need(self, request: Request, receipt: dict | None) -> None: ...
    def readback(self) -> dict | None: ...
    def reconcile(self, request: Request, allocation) -> dict: ...
    def acknowledge(self, plan: dict) -> str: ...


def demand(plan: Plan, shrink_feasible=False):
    if plan.action == Action.WAIT and plan.reason == "no_authorized_spare":
        count = plan.missing_nodes
        return (0 if shrink_feasible and count == 1 else count, count)
    return (0, 0)
