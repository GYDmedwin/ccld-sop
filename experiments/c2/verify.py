"""Cross-check private native allocations, inspector evidence and operator receipts."""

import argparse
from collections import Counter
import json
from pathlib import Path

from experiments.c1.verify import one, read, rows, verify as coordination


def check_probes(records):
    for r in records:
        sample = r["sample"]
        assert r["node"] == sample["node"] and sample["generation"] > 0
        assert sample["state"] in ("IDLE", "IDLE+DRAIN")
        assert sample["used"].split("(")[0] == "gpu:0"
        requested = [(t["kind"], t["device"]) for t in r["targets"]]
        assert requested and len(set(requested)) == len(requested)
        readings = sample["probes"]
        assert [(t["kind"], t["device"]) for t in readings] == requested
        if r["result"] in ("NORMAL", "READY", "SUSPECT"):
            assert sample["valid"] and all(d["value"] is True for d in readings)
        elif r["result"] == "QUARANTINED":
            assert any(d["value"] is False for d in readings)
            assert r["state"] == "IDLE+DRAIN"
        else:
            assert r["result"] == "unknown" and r["state"] == "IDLE"
            assert not sample["valid"] or any(d["value"] is None for d in readings)


def matrix(path):
    events = rows(path / "events.jsonl")
    report = one(events, "reported")
    checks = rows(path / "reviews.jsonl")
    check_probes(checks)
    tickets = report["tickets"]
    assert len(tickets) == len(set(tickets.values())) == 6
    assert min(r["when"] for r in checks) > report["mono"]
    first = [r for r in checks if not r["operator"]]
    assert len(first) == 6
    initial = {r["node"]: r["result"] for r in first}
    assert initial == one(events, "released")["results"]
    assert Counter(initial.values()) == {"NORMAL": 1, "QUARANTINED": 2, "unknown": 3}
    notices = read(path / "received.json")
    assert len(notices) == 5
    pending = {n for n, v in initial.items() if v != "NORMAL"}
    assert (
        {r["node"] for r in notices}
        == pending
        == {r["node"] for r in events if r["event"] == "denied"}
    )
    for r in notices:
        assert r["ticket"] == tickets[r["node"]] and r["result"] == initial[r["node"]]
        assert r["action"] == (
            "inspect_device" if r["result"] == "QUARANTINED" else "verify_probe"
        )
        assert (
            path / "operator" / f'{r["node"]}-{r["ticket"]}-{r["result"]}.json'
        ).is_file()
    held = one(events, "maintenance_held")
    assert held["reason"] == "independent-maintenance"
    admitted = {e["node"]: e for e in events if e["event"] == "admitted"}
    assert set(admitted) == set(tickets) - {held["node"]}
    for n, ticket in tickets.items():
        history = [r for r in checks if r["node"] == n]
        assert history[-1]["result"] == "NORMAL"
        for r in history:
            assert r["ticket"] == ticket
            hint = "".join(
                "/{kind}/{device}/{observed_ns}".format(**t) for t in r["targets"]
            )
            assert report["held"][n].endswith("/" + ticket + hint)
        if n in admitted:
            assert history[-1]["when"] < admitted[n]["mono"]
        else:
            assert one(events, "closed")["statuses"][n] == "IDLE+DRAIN"
    retries = [r for r in checks if r["node"] == one(events, "repair_failed")["node"]]
    assert [r["result"] for r in retries] == ["QUARANTINED", "QUARANTINED", "NORMAL"]
    assert len({r["sample"]["generation"] for r in retries}) == 3
    assert [p["value"] for p in retries[0]["sample"]["probes"]] == [True, False]
    assert {r["sample"]["host"] for r in first if not r["sample"]["valid"]} == {
        "",
        "BROKEN_FORMAT",
    }
    assert any(r["sample"]["probes"][0]["value"] is None for r in first)
    return dict(
        initial=initial,
        notified=len(notices),
        blocked=len(pending),
        repair_still_failed=True,
        allocated_again=sorted(admitted),
        maintenance=held["node"],
    )


def verify(root, repair):
    path = root / "result/joint"
    run = coordination(root)
    events = rows(path / "events.jsonl")
    checks = rows(path / "reviews.jsonl")
    check_probes(checks)
    receipt = read(path / "a/next/referral.json")["review"]
    node = run["grants"]["a"]["new"]
    assert all(
        r["ticket"] == receipt["ticket"]
        and r["node"] == node
        and r["targets"] == [receipt["finding"]]
        for r in checks
    )
    expected = ["QUARANTINED", "SUSPECT", "READY"] if repair else ["READY"]
    assert [r["result"] for r in checks] == expected
    assert len({r["sample"]["generation"] for r in checks}) == len(checks)
    if repair:
        (notice,) = read(path / "received.json")
        assert (
            notice["ticket"] == receipt["ticket"]
            and notice["action"] == "inspect_device"
        )
        assert (
            checks[0]["when"]
            < one(events, "repair_requested")["mono"]
            < checks[1]["when"]
        )
        assert checks[1]["state"] == "IDLE+DRAIN" and checks[1]["operator"]
        assert (
            checks[1]["when"]
            < one(events, "released_drain")["mono"]
            < checks[2]["when"]
        )
    else:
        assert not list((path / "operator").glob("*.json"))
    assert checks[-1]["state"] == "IDLE"
    assert [
        r["generation"]
        for r in events
        if r.get("event") == "return_pass" and r.get("ticket") == receipt["ticket"]
    ] == [checks[-1]["sample"]["generation"]]
    return dict(
        matrix=matrix(root / "result/matrix"),
        joint=dict(
            replacement=node,
            history=expected,
            grants=len(run["grants"]),
            returns=run["returns"],
            final_step=run["grants"]["a/next"]["last"],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--repair", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.root, args.repair), indent=2))
