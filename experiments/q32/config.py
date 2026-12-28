"""Only the guard, pool budget and policy name are exported to slurmctld."""

from pathlib import Path
import json, sys
from prior import inputs

# private backup delay, ordinary arrival, ordinary length, C interrupt,
# first health result, C training horizon, reject first returned node once
cases = {
    "move": (134, 9200, 24, 10400, 11500, 24500, False),
    "ordinary": (44, 450, 118, 9400, 10000, 32500, False),
    "rigid": (125, 9900, 28, 5850, 11500, 18800, True),
    "early": (80, 250, 35, 1900, 0, 16000, False),
}

if __name__ == "__main__":
    name = sys.argv[1]
    cfg = dict(scene=name, start_ms=inputs("fast-fixed0")["start_ms"])
    if name in cases:
        cfg.update(
            zip(
                (
                    "delay_ms",
                    "arrival_ms",
                    "ordinary_steps",
                    "interrupt_ms",
                    "ready_ms",
                    "c_end_ms",
                    "fail_once",
                ),
                cases[name],
            )
        )
        cfg["arrivals"] = {"b": [cfg.pop("arrival_ms"), cfg.pop("ordinary_steps")]}
        if name in ("move", "early"):
            cfg["arrivals"]["d"] = [13100 if name == "move" else 7450, 31]
    Path(sys.argv[2]).write_text(json.dumps(cfg, indent=2))
    print(3, 0, "unified")
