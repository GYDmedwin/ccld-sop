"""Work a running repair could recover over the same interval as a queued job."""

from dataclasses import dataclass
from math import ceil, floor
from typing import Protocol

from .capacity import CapacityPort, Request


@dataclass(frozen=True)
class Work:
    update: int
    remaining: int
    replay: int
    fast_us: int
    stay_us: int
    pause_ms: int
    typical_fast_us: int | None = None
    typical_stay_us: int | None = None
    typical_pause_ms: int | None = None

    @classmethod
    def from_estimate(cls, update, result, *, dual=False):
        """Price both scenarios for the same remaining work and checkpoint."""
        unit = result["tokens_per_update"]
        if not unit or not result.get("forecast") or not result["forecast"]["low"]:
            raise ValueError("missing comparable throughput")
        typical = ()
        if dual:
            typical = (
                ceil(unit * 1e6 / result["forecast"]["typical"]),
                floor(unit * 1e6 / result["rates"]["current"]),
                ceil(1000 * result["handover"]["typical"]),
            )
        return cls(
            update,
            result["remaining_tokens"] // unit,
            result["redo_now_tokens"] // unit,
            ceil(unit * 1e6 / result["forecast"]["low"]),
            floor(unit * 1e6 / result["rates"]["fast_window"]),
            ceil(1000 * result["handover"]["slow"]),
            *typical,
        )


class SharedCapacity(CapacityPort, Protocol):
    def move(self, req: Request, source: str, work: Work, budget_ms: int) -> None: ...
    def status(self, req: Request) -> str: ...
    def cancel(self, req: Request) -> None: ...
    def release(self, req: Request, host: str, keep: list[str]) -> dict: ...
