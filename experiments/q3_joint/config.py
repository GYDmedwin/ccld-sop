"""External workload and fault inputs. No schedule is sent to the controller."""

import json, sys
from pathlib import Path

# Same partition, same controller, same history, fresh native jobs.
WAVES = (
    dict(
        name="survivors",
        micro=dict(c=1),
        faults=dict(h=2400, c=4700),
        end=dict(h=14700, c=14300),
        arrivals={},
    ),
    dict(
        name="withdraw",
        private=True,
        cancel=True,
        faults=dict(c=4200, h=17400),
        end=dict(c=13900, h=27600),
        arrivals=dict(b=[300, 28], d=[1700, 14]),
        review_ms=3800,
    ),
    dict(
        name="joint",
        private=True,
        tcp=True,
        # Offsets from B's first committed update. A held Slurm job may
        # take seconds to start after it wins the native release.
        after_first="b",
        faults=dict(c=50, h=2300),
        end=dict(c=31200, h=35400),
        arrivals=dict(b=[3900, 76], d=[11800, 14]),
        updates=440,
        review_ms=9200,
    ),
    dict(
        name="interrupted",
        faults=dict(h=1400, c=10400),
        end=dict(h=14500, c=24300),
        arrivals={},
        inspect_ms=10000,
        pause="c",
    ),
)

if __name__ == "__main__":
    from prior import inputs

    name, path = sys.argv[1:]
    cfg = dict(scene=name, start_ms=inputs("fast-fixed0")["start_ms"])
    if name.startswith("w"):
        cfg.update(WAVES[int(name[1:])])
    Path(path).write_text(json.dumps(cfg, indent=2))
    print(2, 0, "adaptive")
