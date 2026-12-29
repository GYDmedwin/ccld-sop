"""Join native receipts, the original case, and both independent CPU worker logs."""

from pathlib import Path
import argparse
import json

from experiments.job_watch.verify import audit as continuity, read, rows, workers


def audit(root, *, pilot=False):
    result = continuity(root, lost=True, pilot=pilot)
    log = rows(root / "events.jsonl")

    def single(name):
        (event,) = [r for r in log if r["event"] == name]
        return event

    first, isolated, returned = [
        single(n) for n in ("first", "isolated", "live_return")
    ]
    data = read(root / "station/desk.json")
    request = first["grant"]["request"]
    pending = isolated["record"]["offer"]
    assert pending["pending"]["transfer"] == [first["job"] + "/" + request]
    assert isolated["allocation"] == ["v0001", "v0002", "v0013"]
    assert not pending["ready"] and not pending["hosts"]
    assert isolated["record"]["incident"] == returned["record"]["incident"]
    assert first["mono"] < isolated["mono"] < returned["mono"]
    actions = rows(root / "a/capacity.jsonl")
    assert [
        a["event"]
        for a in actions
        if a["event"] in ("delivery_lost", "lookup_failed", "move_delivery", "activate")
    ] == ["delivery_lost", "lookup_failed"]
    assert all(
        a["request"] == request
        for a in actions
        if a["event"] in ("delivery_lost", "lookup_failed")
    )
    linked, checked, active, final = [
        single(n) for n in ("linked", "idle_checked", "current_job", "busy_checked")
    ]
    assert linked["case"] == result["event"]
    assert (
        single("final")["mono"]
        < linked["mono"]
        < checked["mono"]
        < active["mono"]
        < final["mono"]
    )
    assert sorted(linked["status"]["pending"]["device"]) == sorted(
        [linked["idle"], linked["busy"]]
    )
    assert not checked["status"]["closed"] and checked["status"]["pending"][
        "device"
    ] == [linked["busy"]]
    assert active["allocation"] == ["v0002", "v0009"]
    assert (
        active["status"]["use"] == "training"
        and active["status"]["progress"] == "advanced"
    )
    assert active["node"]["State"] == "ALLOCATED" and active["node"][
        "GresUsed"
    ].startswith("gpu:8")
    assert (
        active["answer"]["question"]["case"] == "device-" + linked["busy"].split("/")[1]
    )
    assert final["status"]["closed"]
    (rec,) = data["evidence"].values()
    assert rec["case"] == result["event"] and len(rec["findings"]) == 2
    samples = read(root / "a/delayed.json")
    assert {f["observation"]["observed_ns"] for f in rec["findings"].values()} == {
        s["observed_ns"] for s in samples
    }
    assert all(rec["start"] <= s["observed_ns"] <= rec["end"] for s in samples)
    assert {f["linked"] for f in rec["findings"].values()} == {
        linked["idle"],
        linked["busy"],
    }
    assert len(data["devices"]) == 2
    for key, n, r in [("idle", "v0001", checked), ("busy", "v0002", final)]:
        case = data["devices"][linked[key]]
        assert case["node"] == n and case["state"] == "NORMAL"
        assert (
            r["probe"]["node"] == n
            and r["probe"]["state"] == "IDLE"
            and r["probe"]["used"].startswith("gpu:0")
        )
        assert r["probe"]["probes"] == [
            dict(kind="port_error", device="sim_rdma0:1", value=True)
        ]
        entries = [
            l
            for l in (root / "site.log").read_text().splitlines()
            if "SOP_SITE DEVICE " in l and "ticket=" + case["ticket"] in l
        ]
        assert (
            len(entries) == 2
            and "state=CHECKING" in entries[0]
            and "state=NORMAL" in entries[1]
        )
    plan = read(root / "holder/cm-plan.json")
    referral = read(root / "holder/cm-status.json")["node_review"]["referrals"]["v0002"]
    assert plan["action"] == "CONTINUE" and plan["target"] == active["allocation"]
    assert referral["status"] == "inspect_on_return" and referral["component"] is True
    assert referral["ticket"] == linked["busy"].split("/")[1]
    assert referral["finding"]["device"] == "sim_rdma0:1"
    retired = read(root / "holder/question.json")["host"] is None
    if retired or not pilot:
        assert retired
        assert any(
            f.get("answer") == active["status"] for f in rec["findings"].values()
        )
        assert isolated["record"]["lost"] == [first["job"] + "/" + request]
    delayed = any(e["event"] == "await_proof" for e in log)
    if delayed or not pilot:
        before = single("await_proof")
        (after,) = [
            e for e in log if e["event"] == "reconcile" and e["name"] == "applied"
        ]
        assert before["request"] == after["request"] and before["mono"] < after["mono"]
        assert before["record"]["incident"] == after["record"]["incident"]
        assert (
            before["record"]["outcome"] == "review"
            and after["record"]["outcome"] == "confirmed"
        )
        assert before["allocation"] == ["v0007", "v0008", "v0013"] and after[
            "allocation"
        ] == ["v0007", "v0013"]
        hold = read(root / "applied/hold.json")
        assert (
            hold["reason"] == "unconfirmed_completion"
            and hold["request"] == after["request"]
        )
        (proof,) = [
            e["proof"]
            for e in rows(root / "applied/capacity.jsonl")
            if e["event"] == "resumed"
        ]
        assert (
            proof["first"] == hold["first"]["step"]
            and proof["digests_checked"]
            and proof["hosts"] == after["allocation"]
        )
    second = workers(
        root / "holder",
        final["workers"],
        final["proof"],
        updates_expected=90,
        fault=False,
    )
    return dict(
        original=result,
        terminal_recheck=result["rechecks"] == 5,
        delayed_activation_proof=delayed,
        question_retired=retired,
        decision=plan["action"],
        holder=second,
        request=request,
        unconfirmed_allocation=isolated["allocation"],
        handoff=linked["case"],
        late_samples=len(rec["findings"]),
        current_owner=active["status"],
        linked_tickets=[linked["idle"], linked["busy"]],
        closed=final["status"]["closed"],
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Inspect earlier pilots without requiring the final post-job inspection",
    )
    args = parser.parse_args()
    print(json.dumps(audit(args.path, pilot=args.pilot), indent=2))
