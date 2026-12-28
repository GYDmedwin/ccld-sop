"""The Runtime -> Job contract. Delivered on a job/attempt/epoch-bound inbox."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class HardwareEvidence:
    """A relevant observation, never a cause or a node disposition."""

    host: str
    device: str | None
    kind: str
    observed_ns: int
    since_ns: int | None = None  # A counter delta covers an interval.


@dataclass(frozen=True, slots=True)
class RuntimeEvent:
    """A replacement for the same event_id. Only changed evidence is sent."""

    event_id: str
    version: int
    observed_ns: int | None
    symptom: str
    domain: str | None
    ranks: tuple[int, ...]  # Candidates for a wait/slow event, confirmed for an exit.
    step: int | None  # Directly associated local step, never a collective sequence.
    common_update: int | None  # Last update verified for all required ranks.
    hardware: tuple[HardwareEvidence, ...] = ()
    exit_code: int | None = None
