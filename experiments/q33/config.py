"""Two standby nodes. Policy inputs contain no recipient or recovery mapping."""

import json, sys
from pathlib import Path
from prior import inputs

name = sys.argv[1]
cfg = dict(scene=name, start_ms=inputs("fast-fixed0")["start_ms"])
if name != "calibrate":
    mode = name.split("-")[0]
    assert mode in ("dedicated", "public", "mixed", "lend", "burst")
    cfg.update(
        private=dict(a=mode == "dedicated", c=mode != "public"),
        allow=mode in ("lend", "burst"),
        fail_once=mode == "burst",
        arrivals=dict(b=[350, 114], d=[9600, 40]),
        faults=dict(c=8100, a=10400 if mode == "burst" else 18500),
        window_ms=28000,
    )
Path(sys.argv[2]).write_text(json.dumps(cfg, indent=2))
print(2, 0, "standby")
