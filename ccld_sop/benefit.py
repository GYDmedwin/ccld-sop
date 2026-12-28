"""Optional replacement of an otherwise usable node. No dependency on CM."""

from dataclasses import dataclass
from math import isfinite
from statistics import median


def _numbers(*values):
    if any(type(v) not in (int, float) or not isfinite(v) or v < 0 for v in values):
        raise ValueError("expected finite nonnegative work, time and rates")


@dataclass(frozen=True)
class Rates:
    before: float
    current: float
    fast_window: float

    def __post_init__(self):
        _numbers(self.before, self.current, self.fast_window)
        if not self.before or not self.current or self.fast_window < self.current:
            raise ValueError("invalid baseline, current or faster in-place rate")


@dataclass(frozen=True)
class Forecast:
    observations: int
    typical: float
    low: float


def estimate(before, pairs):
    """Pairs are (healthy baseline, steady throughput after a comparable switch)."""
    _numbers(before)
    ratios = []
    for old, new in pairs:
        _numbers(old, new)
        if not old or not before:
            raise ValueError("missing baseline")
        # Keep zero returns. Dropping failed handovers biases the result upwards.
        ratios.append(new / old)
    if not ratios:
        return None
    typical, low = before * median(ratios), before * min(ratios)
    _numbers(typical, low)
    return Forecast(len(ratios), typical, low)


@dataclass(frozen=True)
class Pause:
    typical: float
    slow: float
    observations: int
    method: str


def estimate_pause(init_s, samples):
    """Pair a completed move's effective pause with its own restart initialization.

    Apply the current attempt's observed initialization time only to matched
    samples. Never discard uninstrumented slow moves from the downside case.
    """
    durations, residuals = [], []
    if init_s is not None:
        _numbers(init_s)
    for pause, restart_init in samples:
        _numbers(pause)
        durations.append(pause)
        if restart_init is not None:
            _numbers(restart_init)
            if restart_init > pause:
                raise ValueError("restart initialization exceeds the effective pause")
            residuals.append(pause - restart_init)
    if not durations:
        return None
    if init_s is None or len(residuals) != len(durations):
        return Pause(median(durations), max(durations), len(durations), "history")
    return Pause(
        init_s + median(residuals),
        max(max(durations), init_s + max(residuals)),
        len(durations),
        "current_init_plus_residual",
    )


@dataclass(frozen=True)
class Comparison:
    stay_s: float
    required_tps: float | None
    switch_s: float | None
    saved_s: float | None
    conservative_saved_s: float | None

    @property
    def worthwhile(self):
        return self.conservative_saved_s is not None and self.conservative_saved_s > 0


def compare(
    rates,
    remaining,
    wait_s,
    pause_s,
    redo_now,
    forecast,
    *,
    fresh=False,
    slow_pause_s=None,
):
    """Continue during the wait. By default roll back to a checkpoint already on disk.

    With a fixed checkpoint all work during the wait must be replayed, too.
    'fresh' is a sensitivity calculation for a boundary saved at handover.
    """
    _numbers(remaining, wait_s, pause_s, redo_now)
    if slow_pause_s is None:
        slow_pause_s = pause_s
    _numbers(slow_pause_s)
    if slow_pause_s < pause_s:
        raise ValueError("slow pause cannot be shorter than typical")
    if fresh and redo_now:
        raise ValueError("a fresh handover cannot also use an older checkpoint")
    stay = remaining / rates.current
    budget = stay - wait_s - pause_s
    if budget <= 0:
        return Comparison(stay, None, None, None, None)

    def work(rate):
        return max(0, remaining - rate * wait_s) if fresh else remaining + redo_now

    required = work(rates.current) / budget
    if forecast is None or not forecast.typical:
        return Comparison(stay, required, None, None, None)
    _numbers(forecast.typical, forecast.low)
    if forecast.low > forecast.typical:
        raise ValueError("invalid forecast range")
    switch = wait_s + pause_s + work(rates.current) / forecast.typical
    saved = stay - switch
    fast = rates.fast_window
    safe = None
    if forecast.low:
        safe = min(
            saved,
            remaining / fast - (wait_s + slow_pause_s + work(fast) / forecast.low),
        )
    return Comparison(stay, required, switch, saved, safe)
