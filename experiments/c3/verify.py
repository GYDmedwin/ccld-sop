"""Audit the site snapshot against the independent controller and C1/C2 receipts."""

import argparse
from collections import Counter
import json
from pathlib import Path

from experiments.c1.verify import one, read, rows
from experiments.c2.verify import verify as release_review


def snapshot(path):
    ledger = read(path / "station/desk.json")
    outcomes = read(path / "c3.json")
    delivered = list(ledger["deliveries"].values())
    assert all(n["route"] in ("slurm", "inbox", "superseded") for n in delivered)
    # Count accepted notices, not recipients who read them.
    inbox = path / "station/inbox"
    assert len(list(inbox.rglob("*.json"))) == sum(
        n["route"] == "inbox" for n in delivered
    )
    for n in delivered:
        if n["route"] == "inbox":
            assert any(
                dict(read(p), route="inbox") == n
                for p in (inbox / n["channel"] / n["job"]).glob("*.json")
            )
    return ledger, outcomes, delivered


def support(path):
    d, outcomes, notices = snapshot(path)
    events = rows(path / "events.jsonl")

    def pending(label):
        return {
            k: len(v) for k, v in one(events, label)["status"]["pending"].items() if v
        }

    assert pending("outage") == dict(dispatch=2, training=1, help=1)
    assert pending("blocked") == pending("claimed") == dict(training=1, help=1)
    assert pending("withdrawn") == dict(training=1)
    assert one(events, "replaying")["status"]["closed"]
    assert [n["kind"] for n in notices if n["channel"] == "user"] == [
        "blocked",
        "checkpoint",
        "impact",
        "impact",
    ]
    assert [n["kind"] for n in notices if n["channel"] == "operator"] == ["review"] * 3
    assert "Loaded step 16" in next(n["text"] for n in notices if n["kind"] == "impact")
    assert pending("progress") == dict(transfer=1)
    assert pending("missing") == dict(transfer=1, help=1)
    assert pending("changed") == pending("checked") == dict(transfer=1, help=2)
    assert pending("early_denied") == dict(transfer=1, help=1)
    assert pending("exited").get("help") == 1
    assert pending("returned") == dict(help=1)
    assert one(events, "settled")["status"]["closed"] and outcomes["support"]["closed"]
    (hold,) = [x for x in d["cases"].values() if x.get("request")]
    (query,) = [x for x in d["cases"].values() if x["epoch"] == 1]
    assert hold["common"] == 25 and hold["progress"] == "advanced"
    assert query["progress"] == "advanced" and query["common"] == 26
    assert (
        hold["epoch"] == 0
        and hold["owner"] == hold["resolution"]["actor"] == "resource-owner"
    )
    (transfer,) = d["transfers"].values()
    native = one(events, "delivery")["receipt"]
    assert hold["request"] == native["request"] == transfer["request"]
    assert (
        transfer["status"] == native["status"] == "DELIVERED" and transfer["returned"]
    )
    assert (
        native["new_host"] == transfer["target"]
        and native["new_host"] in native["allocation"]
    )
    raw = (path / "controller.log").read_text()
    assert (
        "status=VERIFIED" not in raw
        and "unverified_return job={job} request={request} node={target}".format(
            **transfer
        )
        in raw
    )
    assert (
        "node=" + transfer["target"] + " before=CHECKING after=READY"
        in raw.split("unverified_return")[-1]
    )
    return dict(
        retried=2,
        user=[n["kind"] for n in notices if n["channel"] == "user"],
        pending_after_epoch_change=pending("changed"),
        after_exit=pending("exited"),
        returned_without_commit=transfer["target"],
        after_review=pending("settled"),
    )


def verify(root):
    result = release_review(root, True)
    result["support"] = support(root / "result/support")
    for scene in ("matrix", "joint"):
        path = root / "result" / scene
        d, outcomes, notices = snapshot(path)
        assert all(r["closed"] for r in outcomes.values() if r["observed"])
        received = read(path / "received.json")
        accepted = read(path / "accepted.json")
        assert {
            (v["node"], v["ticket"])
            for v in accepted.values()
            if v.get("owner") == "device-owner"
        } == {(v["node"], v["ticket"]) for v in received}
        assert all(
            v["state"] in ("QUARANTINED", "CHECKING")
            for v in accepted.values()
            if v.get("owner")
        )
        assert all(
            d["devices"][k].get("owner") == v.get("owner") for k, v in accepted.items()
        )
        if scene == "matrix":
            assert outcomes["batch"]["closed"] and len(d["devices"]) == 6
            assert not notices
            assert [
                v["node"]
                for v in d["devices"].values()
                if v.get("checked") == "independent_maintenance"
            ] == [result["matrix"]["maintenance"]]
            continue
        assert set(outcomes) == set("aceh") and all(
            o["closed"] for o in outcomes.values()
        )
        assert len(d["transfers"]) == result["joint"]["grants"] == 5
        assert all(
            t["status"] == "VERIFIED" and (t["source"] == "-" or t["released"])
            for t in d["transfers"].values()
        )
        assert sum(t.get("released", False) for t in d["transfers"].values()) == 3
        assert len(d["terminal"]) == 2 and len(d["devices"]) == 1
        for t in d["transfers"].values():
            assert any(
                row["id"] == t["request"]
                and row["job"] == t["job"]
                and row["result"] == "resumed"
                for row in d["cases"].values()
            )
            if t["ticket"] != "-":
                device = d["devices"][t["job"] + "/" + t["ticket"]]
                assert (
                    device["node"] == t["source"] == result["joint"]["replacement"]
                    and device["state"] == "READY"
                )
        log = (path / "site.log").read_text().splitlines()
        expected = [
            r.split("record=SOP3:IMPACT:")[1].split("/")
            for r in log
            if "IMPACT job=" in r and "notify=1" in r
        ]
        assert not any("applied" in r for r in expected)
        assert any("degraded" in r for r in expected)
        assert all(v["channel"] == "user" and v["kind"] == "impact" for v in notices)
        assert Counter((x[4], int(x[2])) for x in expected) == Counter(
            (v["reference"], v["revision"]) for v in notices
        )
        result[scene].update(
            routes=dict(Counter(n["route"] for n in notices)),
            closed=sorted(outcomes),
            source_releases=3,
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(verify(parser.parse_args().root), indent=2))
