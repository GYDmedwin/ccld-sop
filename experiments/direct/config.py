"""Inputs are specified independently of scheduling and restart decisions."""

import json
import sys
from pathlib import Path

SCENES = ("steady", "stuck", "both", "clear")
ARMS = ("plain", "once", "save", "rate", "revoke")


def inputs(case):
    if case == "calibrate":
        return {"scene": case}
    scene, arm, rep = case.split("-")
    assert scene in SCENES and arm in ARMS and rep in ("1", "2")
    return dict(
        scene=scene,
        arm=arm,
        block=int(rep),
        tcp=True,
        updates=288,
        arrivals={"b": [1900, 100]},
        faults={},
        initial_ms=15600,
        next_ms=22600,
        return_ms=3900,
        withhold=scene != "steady",
        later_ms={"both": 60, "clear": 0}.get(scene, 112),
    )


def lane(i):
    cases = []
    for block, k in ((1, i), (2, (i + 2) % 4)):
        arms = ARMS[k:] + ARMS[:k]
        for arm in arms if block == 1 else reversed(arms):
            cases.append(f"{SCENES[k]}-{arm}-{block}")
    return cases


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(inputs(sys.argv[1]), indent=2))
