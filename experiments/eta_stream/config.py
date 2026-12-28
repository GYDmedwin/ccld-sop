"""All times are milliseconds from a common start, independent of dispatch."""

import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    from stream_base import WAVES
else:
    from experiments.eta.config import WAVES as BASE

    WAVES = (BASE[0], BASE[3])

ORDERS = {
    1: ("pF1", "lE1", "pE1", "lF1"),
    2: ("lF2", "pE2", "lE2", "pF2"),
}
FOLLOW = {
    "e": [31000, 48],
    "f": [36000, 32],
    "g": [44900, 40],
    "i": [51300, 28],
    "j": [58900, 52],
    "k": [65400, 32],
    "l": [72100, 46],
    "m": [79000, 38],
}


def inputs(name, start, arm):
    cfg = dict(scene=name, start_ms=start)
    if name == "w0":
        assert arm in sum(ORDERS.values(), ())
        base = WAVES[int(arm[0] == "l")]
        cfg.update(
            base,
            private=True,
            tcp=True,
            updates=360,
            review_ms=750,
            return_ms=3900,
            window_s=100,
            late_ms=54000,
        )
        cfg["arrivals"] = {**base["arrivals"], **FOLLOW}
        if arm.startswith("p"):
            cfg["arrivals"]["d"] = [1900, 80]
        cfg["faults"] = dict(base["faults"], z=68000)
        cfg["end"] = dict(base["end"], z=87900)
    return cfg


if __name__ == "__main__":
    from prior import inputs as baseline

    name, path = sys.argv[1:]
    arm = os.environ.get("E0_ARM", name)
    assert name in (*sum(ORDERS.values(), ()), "calibrate", "w0")
    Path(path).write_text(
        json.dumps(inputs(name, baseline("fast-fixed0")["start_ms"], arm), indent=2)
    )
    print(2, int(name in sum(ORDERS.values(), ())), "adaptive")
