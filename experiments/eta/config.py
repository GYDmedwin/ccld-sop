"""Same E0 schedule, plus a variant where H finishes later during C's return."""

import json
import sys
from pathlib import Path

if __name__ == "__main__":
    from base_e0 import WAVES as ORIGINAL, inputs as baseline
    from prior import inputs as prior
else:
    from experiments.e0.config import WAVES as ORIGINAL, inputs as baseline

ARMS = ("joint", "eta")
WAVES = (*ORIGINAL, dict(ORIGINAL[1], name="review", end=dict(h=22200, c=25600)))


def inputs(name, start):
    if name == "w3":
        return dict(baseline("w1", start), scene=name, **WAVES[3])
    return baseline(name, start)


if __name__ == "__main__":
    name, path = sys.argv[1:]
    assert name in (*ARMS, "calibrate") or name in [f"w{i}" for i in range(len(WAVES))]
    Path(path).write_text(
        json.dumps(inputs(name, prior("fast-fixed0")["start_ms"]), indent=2)
    )
    print(2, 1, "adaptive")
