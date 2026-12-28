"""External events in ms from a common clock. No workload depends on a grant."""

import json
import sys
from pathlib import Path

ARMS = ("local", "joint", "live")
WINDOW = 36
WAVES = (
    dict(
        name="gap",
        faults=dict(h=2500, c=15600),
        end=dict(h=10800, c=24400),
        arrivals=dict(b=[400, 46], d=[1900, 24]),
    ),
    dict(
        name="tail",
        faults=dict(h=3200, c=11000),
        end=dict(h=19300, c=25600),
        arrivals=dict(b=[400, 116], d=[11800, 108]),
    ),
    dict(
        name="burst",
        faults=dict(h=3800, c=6400),
        end=dict(h=16700, c=21300),
        arrivals=dict(b=[400, 98], d=[1900, 36]),
    ),
)


def inputs(name, start):
    cfg = dict(scene=name, start_ms=start)
    if name.startswith("w"):
        cfg.update(
            WAVES[int(name[1:])],
            private=True,
            tcp=True,
            updates=360,
            review_ms=750,
            return_ms=3900,
            window_s=WINDOW,
        )
    return cfg


if __name__ == "__main__":
    from prior import inputs as baseline

    name, path = sys.argv[1:]
    assert name in (*ARMS, "calibrate") or name in [f"w{i}" for i in range(len(WAVES))]
    Path(path).write_text(
        json.dumps(inputs(name, baseline("fast-fixed0")["start_ms"]), indent=2)
    )
    print(2, int(name in ("local", "joint")), "adaptive")
