"""Lab only. Re-use the same native placements after a full quiescent boundary."""

import json, os, time
from pathlib import Path
import expand as e
import inventory as inv

e.isolate()
assert not e.run("squeue", "-h", "-o", "%i")
events = [json.loads(s) for s in Path("events.jsonl").read_text().splitlines()]
last = next(x for x in events if x.get("phase") == "final")
assert all(j["JobState"] in ("COMPLETED", "CANCELLED") for j in last["jobs"].values())
repairs = sorted(x["node"] for x in events if x["event"] == "inject")
assert repairs == ["v0004", "v0007"]
for n in repairs:
    assert inv.state(n)["State"] == "DOWN"
    e.run("scontrol", "update", "NodeName=" + n, "State=RESUME")
    assert inv.inspect(n)
cleared = []
for n, (_, _, comment) in last["nodes"].items():
    if comment == "SOP2/READY/0":
        assert inv.inspect(n) and inv.report(n, "LAB_FREE") == "SOP2/NORMAL/0"
        cleared.append(n)
Path(os.environ["OUT"], "boundary.json").write_text(
    json.dumps(dict(repaired=repairs, cleared=cleared, mono=time.monotonic_ns()))
)
