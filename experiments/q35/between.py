"""Re-create the next two *native* training allocations on the same controller."""

from pathlib import Path
import json, os, time
import expand as e
import inventory as inv

e.isolate()
assert not e.run("squeue", "-h", "-o", "%i")
events = [json.loads(x) for x in Path("events.jsonl").read_text().splitlines()]
last = next(x for x in events if x.get("phase") == "final")
assert all(j["JobState"] == "COMPLETED" for j in last["jobs"].values())
repairs = sorted(x["node"] for x in events if x["event"] == "inject")
assert repairs == ["v0002", "v0005"]
for n in repairs:
    assert inv.state(n)["State"] == "DOWN"
    e.run("scontrol", "update", "NodeName=" + n, "State=RESUME")
    assert inv.inspect(n)
# Only after the final PASS. Reset the lab placements, not any estimator,
# job ID, pending need, revision, or daemon. No RELEASE in production code.
for n in ("v0007", "v0008"):
    assert inv.inspect(n) and inv.state(n)["Comment"] == "SOP2/READY/0"
    assert inv.report(n, "LAB_FREE") == "SOP2/NORMAL/0"
Path(os.environ["OUT"], "boundary.json").write_text(
    json.dumps(dict(repaired=repairs, mono=time.monotonic_ns()))
)
