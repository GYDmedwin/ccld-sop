"""External clock only. The controller sees neither the next interruption nor PASS time."""

import json
import sys
from pathlib import Path
import os

# One lane per trace, rotated policy order within lanes.
LANES = (("near", "SEU"), ("far", "EUS"), ("slip", "USE"), ("gap", "UES"))
POLICIES = dict(S="0", E="5000", U="unlimited")


def inputs(scene, start):
    assert scene in dict(LANES)
    return dict(
        scene=scene,
        start_ms=start,
        private=False,
        tcp=True,
        updates=360,
        window_s=80,
        late_ms=40000,
        end=dict(h=13200, c=36500, z=70500),
        faults=dict(h=2500, c=18100 if scene == "gap" else 13700, z=52000),
        arrivals=dict(
            b=[21100, 46],
            d=[26100, 54],
            e=[32300, 34],
            f=[40100, 42],
            g=[47900, 36],
            i=[55300, 28],
            j=[63200, 40],
        ),
        initial_ms=15000,
        hint_ms=13000 if scene == "far" else 3900,
        physical_ms=13000 if scene in ("far", "slip") else 3900,
        return_ms=3900,
    )


if __name__ == "__main__":
    from prior import inputs as previous

    name, path = sys.argv[1:]
    start = previous("fast-fixed0")["start_ms"]
    if name == "calibrate":
        cfg = dict(scene=name, start_ms=start)
    else:
        arm = os.environ.get("E0_ARM", name)
        scene, policy = arm.split("-")
        assert name in (arm, "w0") and policy in POLICIES
        cfg = inputs(scene, start)
    Path(path).write_text(json.dumps(cfg, indent=2) + "\n")
    print(2, 0, "adaptive")
