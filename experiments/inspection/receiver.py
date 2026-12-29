"""Operator test inbox only. No external contacts."""

from pathlib import Path
import sys, json

inbox = Path(sys.argv[1])
seen = {}
for path in sorted(inbox.glob("*.json")):
    event = json.loads(path.read_text())
    assert event["node"] == "v0002" and event["ticket"] == sys.argv[2]
    assert event["finding"]["device"] == "sim_rdma0:1"
    assert event["finding"]["kind"] == "port_error"
    result = event["result"]
    assert result not in seen
    if result == "QUARANTINED":
        assert event["drained"] and event["action"] == "inspect_device"
    else:
        assert result == "unknown" and event["action"] == "verify_probe"
    seen[result] = event
with (inbox.parent / "received.json").open("x") as out:
    json.dump(seen, out, indent=2)
