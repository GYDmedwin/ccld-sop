"""Factorial CPU training scenarios. No winner or move outcome in the inputs."""
import json
import sys
from pathlib import Path

SCENES = ("steady", "delayed", "relief", "both")
# Two complete blocks, reversed order in the second, rotating CPU sets.
ORDERS = ("IED", "EDI", "DIE", "DEI")


def lane(i):
    return [f"{SCENES[k]}-{arm}-{rep}"
            for rep, k in ((1,i), (2,(i+2)%4))
            for arm in (ORDERS[k] if rep==1 else ORDERS[k][::-1])]


def inputs(case):
    if case == "calibrate":
        return dict(scene=case)
    name, policy, rep = case.split("-")
    assert name in SCENES and policy in "IED" and rep in ("1","2")
    return dict(scene=name, policy=policy, block=int(rep), tcp=True, updates=288,
                arrivals={"b":[1900,100]}, faults={}, late_ms=250000,
                initial_ms=15600, next_ms=22600, return_ms=3900,
                withhold=name in ("both","delayed"),
                later_ms=60 if name in ("both","relief") else 112)


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(inputs(sys.argv[1]), indent=2))
