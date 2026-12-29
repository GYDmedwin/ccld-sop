"""Verify the private controller, training and operator records independently."""

from pathlib import Path
import json
import sys


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def inspect(folder):
    mode = folder.name
    job = folder / "a"
    request = read(job / "submitted.json")
    referral = read(job / "referral.json")
    ticket = referral["review"]["ticket"]
    op = request["request"]
    overlap = min(request["end"], referral["end"]) - max(
        request["start"], referral["start"]
    )
    if mode == "parallel":
        assert overlap > 0
    log = (folder / "controller.log").read_text()
    assert log.count("reason=owner_referral") == 1
    decisions = [
        x.split("status=")[1].split()[0]
        for x in log.splitlines()
        if "decision job=" in x and "request=" + op in x
    ]
    assert decisions == ["QUEUED", "OFFER", "DELIVERED", "VERIFIED"]
    position = log.index("reason=owner_referral")
    if mode == "before":
        assert position < log.index("status=QUEUED")
    elif mode == "queued":
        assert log.index("status=QUEUED") < position < log.index("status=OFFER")
    elif mode == "delivered":
        assert log.index("status=DELIVERED") < position < log.index("status=VERIFIED")
    assert log.index("status=VERIFIED") < log.index("reason=released_needs_check")
    data = rows(job / "capacity.jsonl")

    def one(kind):
        (record,) = [item for item in data if item["event"] == kind]
        return record

    assert one("move")["request"]["request_id"] == op
    assert one("move_delivery")["receipt"]["new_host"] == "v0003"
    assert one("verified")["reply"] == "VERIFIED:" + op + ":v0003"
    assert one("release")["node"] == "v0002"
    assert one("complete")["step"] == 192
    assert read(job / "inventory.json")["owned"] == ["v0001", "v0003"]
    assert one("resumed")["mono"] < one("verified")["mono"] < one("release")["mono"]
    fresh = [x["common"] for x in data if x["event"] == "refresh"]
    if mode == "queued":
        assert fresh
    ckpt = read(job / "retire.json")["checkpoint"]
    streams = []
    for rank in (0, 1):
        file = f"worker-{rank}.jsonl"
        original = [x for x in rows(job / file) if x["event"] == "update"]
        new = rows(job / "next" / file)
        assert new[0]["event"] == "restored" and new[0]["step"] == ckpt
        assert new[0]["state"] == original[ckpt - 1]["state"]
        proof = read(job / "next" / f"proof-{rank}.json")
        assert proof["request"] == op and proof["step"] == ckpt + 1
        assert proof["host"] == ["v0001", "v0003"][rank]
        updates = [x for x in new if x["event"] == "update"]
        assert proof["state"] == updates[0]["state"]
        assert [x["step"] for x in updates] == list(range(ckpt + 1, 193))
        assert all(x["state"] == y["state"] for x, y in zip(original[ckpt:], updates))
        streams.append([x["state"] for x in original[:ckpt] + updates])
    assert streams[0] == streams[1]
    site = {item["event"]: item for item in rows(folder / "events.jsonl")}
    assert site["unknown"]["stale_rejected"]
    assert site["returned"]["members"] == ["v0001", "v0003"]
    assert site["done"]["final"]["Comment"].startswith("SOP2/NORMAL/0/" + ticket)
    raw = job / "rdma-1.jsonl"
    if raw.exists():
        first, duplicate = rows(raw)
        assert first == duplicate and first["event"] == "port_error"
        assert first["pid"] == rows(job / "events/1.jsonl")[0]["pid"]
        assert site["done"]["standby"] == "SOP2/READY/0"
    received = read(folder / "received.json")
    actual = [read(f) for f in (folder / "operator").glob("*.json")]
    assert len(actual) == len(received) and all(
        r == received[r["result"]] for r in actual
    )
    assert all(
        r["ticket"] == ticket and r["finding"] == referral["review"]["finding"]
        for r in actual
    )
    assert "unknown" in received
    if mode == "before":
        assert len(received) == 1 and "isolated" not in site
    else:
        assert len(received) == 2 and received["QUARANTINED"]["drained"]
        assert site["denied"]["node"]["State"] == "IDLE+DRAIN"
        assert site["retested"]["node"]["State"] == "IDLE+DRAIN"
        assert log.count("reason=FAIL") == 1
    if mode == "delivered":
        assert "reused" not in site
        assert site["done"]["final"]["Reason"] == "independent-maintenance"
    else:
        assert site["reused"]["node"]["State"] == "ALLOCATED"
    return dict(
        mode=mode,
        input="raw virtual RDMA" if raw.exists() else "runtime event",
        overlap_ms=round(max(overlap, 0) / 1e6, 3),
        submitted=one("move")["common"],
        refreshed=fresh,
        decided=one("approved")["common"],
        checkpoint=ckpt,
        first_after_restore=ckpt + 1,
        final_step=len(streams[0]),
        digest=streams[0][-1],
        timeout_samples=site["done"]["samples"].count("unreachable"),
        notifications=sorted(received),
        denied="denied" in site,
        reused="reused" in site,
        original=site["done"]["final"]["State"],
        spare=site["done"].get("standby"),
    )


if __name__ == "__main__":
    base = Path(sys.argv[1])
    assert (base / "outer.exit").read_text().strip() == "0"
    assert "PARENT_STILL_RUNNING" in (base / "control.log").read_text()
    assert (base / "accounting.txt").read_text().startswith("COMPLETED|")
    findings = [
        inspect(base / "result" / mode)
        for mode in ("before", "parallel", "queued", "delivered")
    ]
    assert len({x["digest"] for x in findings}) == 1
    print(json.dumps(findings, indent=2))
