"""The history and future workload are crossed independently. No predicted K."""

import json, sys
from pathlib import Path
from prior import inputs

name = sys.argv[1]
cfg = dict(scene=name, start_ms=inputs("fast-fixed0")["start_ms"])
policy = "standby"
if name != "calibrate":
    variant, pattern = name.split("-")
    assert variant in ("one", "fixed", "d262", "d263", "change") and pattern in (
        "gap",
        "pair",
    )
    adaptive = variant not in ("one", "fixed")
    if adaptive:
        policy = "adaptive"
    days = {"d262": [262], "d263": [263], "change": [262, 263]}.get(variant, [])
    history = json.loads(Path(__file__).with_name("history.json").read_text())
    cfg.update(
        private=dict(a=False, c=True),
        allow=variant != "fixed",
        fail_once=False,
        arrivals=dict(b=[350, 114], d=[9600, 40]),
        faults=dict(c=8100, a=18500) if pattern == "gap" else dict(a=8100, c=10400),
        window_ms=28000,
        reports=[
            dict(at_ms=i * 7000, day=d, bins=history[str(d)])
            for i, d in enumerate(days)
        ],
    )
Path(sys.argv[2]).write_text(json.dumps(cfg, indent=2))
print(2, 0, policy)
