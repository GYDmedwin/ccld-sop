"""Only the driver reads the injection schedule. The controller starts cold."""

import json
import sys
from pathlib import Path

MODES = {"live": 0, "one": 1, "two": 2}
WAVES = ("gap", "gap", "pair", "pair", "gap", "gap")
WIDTH = 65000


def workload(i):
    return dict(
        scene=f"w{i}",
        private=dict(a=False, c=True),
        allow=True,
        fail_once=False,
        arrivals=dict(b=[350, 114], d=[9600, 40]),
        faults=dict(a=8100, c=10400 if WAVES[i] == "pair" else 20300),
        a_end_ms=18700,
        window_ms=30000,
    )


if __name__ == "__main__":
    from prior import inputs

    name, path = sys.argv[1:]
    cfg = dict(scene=name, start_ms=inputs("fast-fixed0")["start_ms"])
    if name.startswith("w"):
        cfg.update(workload(int(name[1:])))
    Path(path).write_text(json.dumps(cfg, indent=2))
    print(2, MODES.get(name, 0), "adaptive")
