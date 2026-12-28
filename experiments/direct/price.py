"""Independent two-rank launcher pricing. No process or scheduling calls."""

from math import ceil, isfinite
from statistics import median

WINDOW = 16
REFERENCE = 24


def _step_us(streams, end, width):
    # Take local differences before comparing the two ranks' elapsed times.
    elapsed = []
    for rank in (0, 1):
        rows = [streams[rank][i] for i in range(end - width, end + 1)]
        ticks = []
        for i, row in enumerate(rows, end - width):
            t = row["mono"]
            if (
                type(t) is not int
                or t <= 0
                or (ticks and t <= ticks[-1])
                or row["event"] != "update"
                or row["step"] != i
                or row["rank"] != rank
                or row["samples"] != 6 * i
                or row["worker_pid"] != streams[rank][1]["worker_pid"]
            ):
                raise ValueError("invalid worker interval")
            ticks.append(t)
        elapsed.append(ticks[-1] - ticks[0])
    return max(elapsed) / (width * 1000)


def quote(streams, common, saved, total, profile):
    """Price one move using a caller-validated checkpoint and observed repair.

    The original TCP fixture has a 40-update healthy prefix. For varying
    switch points pass repair_step from the transport receipts. The caller
    establishes the common step and checks membership before using a price.
    """
    try:
        repair = profile.get("repair_step", 41)
        if (
            not all(type(n) is int for n in (common, saved, total, repair))
            or not 0 < saved <= common < total <= 999_999_999
            or repair <= REFERENCE + 1
            or common < repair + 2 * WINDOW
        ):
            return None
        before = _step_us(streams, repair - 1, REFERENCE)
        stay = int(_step_us(streams, common, WINDOW))
        ratios, pauses = [], []
        seen = {profile.get("attempt")}
        for s in profile["history"]:
            if (
                s["kind"] != "replacement"
                or s["profile"] != profile["profile"]
                or not s["attempt"]
                or s["attempt"] in seen
            ):
                continue
            seen.add(s["attempt"])
            old, new, pause = s["before_tps"], s["after_tps"], s["pause_s"]
            if (
                not all(
                    type(x) in (int, float) and isfinite(x) for x in (old, new, pause)
                )
                or min(old, new) <= 0
                or pause < 0
            ):
                return None
            ratios.append(new / old)
            pauses.append(pause * 1000)
        if not ratios or stay <= before:
            return None
        fast, typical = ceil(before / min(ratios)), ceil(before / median(ratios))
        if not (
            0 < typical < stay <= 999_999_999
            and fast <= 999_999_999
            and max(pauses) <= 999_999
        ):
            return None
        return dict(
            update=common,
            remaining=total - common,
            replay=common - saved,
            fast_us=fast,
            stay_us=stay,
            pause_ms=ceil(max(pauses)),
            typical_fast_us=typical,
            typical_stay_us=stay,
            typical_pause_ms=ceil(median(pauses)),
        )
    except (
        ArithmeticError,
        AttributeError,
        IndexError,
        KeyError,
        TypeError,
        ValueError,
    ):
        return None


def beneficial(work, wait_s=0):
    """Only a positive typical gain after waiting, handoff and replay qualifies."""
    if (
        not work
        or type(wait_s) not in (int, float)
        or not isfinite(wait_s)
        or wait_s < 0
    ):
        return False
    left = work["remaining"]
    move_us = (
        (left + work["replay"]) * work["typical_fast_us"]
        + 1000 * work["typical_pause_ms"]
        + 1_000_000 * wait_s
    )
    return left * work["typical_stay_us"] > move_us
