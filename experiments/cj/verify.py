"""Cross-check controller, site and job records for the private feedback run."""

import argparse
import json
from pathlib import Path

from experiments.c1.verify import one, read, records, rows
from experiments.c3.verify import verify as site_regression


def verify(root):
    path = root / "result/feedback"
    site = read(path / "station/desk.json")
    events = rows(path / "events.jsonl")
    log = (path / "controller.log").read_text()
    decisions = records(log, "decision")
    requests = records(log, "need")
    cases = list(site["cases"].values())

    def statuses(req):
        return [r["status"] for r in decisions if r["request"] == req]

    def reviewed(fact, actor):
        req = fact["request"]
        (case,) = [c for c in cases if c.get("retired_request") == req]
        assert case["state"] == "withdrawn" and case["resolution"] == "withdrawn"
        assert case["review"]["fact"] == fact and case["review"]["actor"] == actor
        assert case["revision"] == fact["revision"] + 1
        assert case["ticket"] == fact["ticket"] and (
            not actor or case["review"]["proof"]
        )
        assert statuses(req) == ["QUEUED", "NO_CAPACITY"]
        assert site["transfers"][fact["job"] + "/" + req]["status"] == "NO_CAPACITY"

    questions = [r for r in events if r["event"] == "question"]
    assert len({r["question"]["case"] for r in questions}) == len(questions) == 3
    assert [r["question"]["revision"] for r in questions] == [1, 3, 5]
    assert [r["progress"] for r in questions] == ["advanced", "unconfirmed", "advanced"]
    assert [r["answer"]["common"] for r in questions] == [11, 20, 31]
    assert questions[-1]["late_ignored"]
    for r in questions:
        assert r["answer"]["question"] == r["question"] and r["retired"]
        (c,) = [c for c in cases if c["id"] == r["question"]["case"]]
        assert c["state"] == "withdrawn" and "question" not in c

    changes = [e for e in events if e["event"] == "checkpoint_change"]
    a = rows(path / "a/capacity.jsonl")
    assert [r["event"] for r in a] == [
        "submit",
        "withdrawn",
        "escalated",
        "rechecked",
    ] * 3
    assert [r["request"]["update"] for r in a[::4]] == [1, 2, 3]
    assert [r["next_step"] for r in changes] == [2, 3, None]
    assert [r["reviewer"] for r in changes] == ["automatic", "on-call", "automatic"]
    assert changes[-1]["result"]["reason"] == "no_recovery_point"
    for i, r in enumerate(changes):
        req = a[i * 4]["request"]["request_id"]
        assert r["fact"]["request"] == r["old"] == req
        reviewed(r["fact"], "on-call" if i == 1 else None)
        assert all(a[i * 4 + j]["request"] == req for j in (1, 2, 3))
        assert read(path / f"a/handover-{req}.json")["action"] == "withdraw"
        assert read(path / f"a/reviewed-{req}.json")["status"] == "WITHDRAWN"
        assert r["result"]["action"] == "WAIT"
    fixture = changes[0]["fact"]["job"]
    assert any(
        c["job"] == fixture
        and c.get("reason") == "no_recovery_point"
        and c.get("state") == "open"
        for c in cases
    )
    assert (
        sum(
            n["job"] == fixture and n["kind"] == "blocked"
            for n in site["deliveries"].values()
        )
        == 1
    )

    h = path / "h"
    cap = rows(h / "capacity.jsonl")
    assert [r["event"] for r in cap] == [
        "submit",
        "readback",
        "escalated",
        "rechecked",
        "submit",
        "readback",
        "activate",
        "resumed",
        "verified",
    ]
    old, new = [r["request"]["request_id"] for r in cap if r["event"] == "submit"]
    assert len(set(r["request"] for r in requests)) == len(requests) == 5
    assert old != new and cap[2]["site_reason"] == "deadline"
    waiting = one(events, "waiting_for_operator")
    review = one(events, "assisted")
    assert waiting["request"] == review["old"] == old and waiting["state"].startswith(
        "SOP2/READY/0"
    )
    assert waiting["receipt"]["Comment"].startswith("NO_CAPACITY:" + old + ":")
    assert waiting["mono"] < review["mono"] and review["pending"]["training"]
    assert cap[2]["mono"] < waiting["mono"] < cap[3]["mono"] < cap[4]["mono"]
    assert read(h / "recheck.json") == review["fact"]
    reviewed(review["fact"], "on-call")
    assert statuses(new) == ["QUEUED", "OFFER", "DELIVERED", "VERIFIED"]
    restored = one(events, "restored")
    host = restored["returned"]
    assert restored["status"]["closed"] and cap[-1]["reply"] == f"VERIFIED:{new}:{host}"
    plan, first, final = [
        read(h / (f + ".json")) for f in ("plan", "first_commit", "committed")
    ]
    timeline = rows(h / "timeline.jsonl")
    assert (
        one(timeline, "authorize")["request"]
        == plan["request"]
        == first["request"]
        == final["request"]
        == new
    )
    assert plan["mode"] == "replace" and plan["rank_to_host"]["1"] == host
    assert first["step"] == plan["replay"] == cap[4]["request"]["update"] + 1
    assert first["step"] < final["step"] and final["coverage_ok"]
    assert sorted(p["active"]["rank"] for p in first["proofs"]) == [0, 1, 2]
    assert {p["active"]["state"] for p in first["proofs"]} == {plan["expected_state"]}
    assert {p["update"]["step"] for p in first["proofs"]} == {first["step"]}
    assert len({p["update"]["state"] for p in first["proofs"]}) == 1
    assert [r["after"] for r in records(log, "state") if r["node"] == host][-3:] == [
        "SUSPECT",
        "CHECKING",
        "READY",
    ]
    return dict(
        questions=[
            dict(
                revision=r["question"]["revision"],
                progress=r["progress"],
                common=r["answer"]["common"],
            )
            for r in questions
        ],
        late_reply_ignored=True,
        checkpoint_fixture=dict(
            submitted_at=[1, 2, 3],
            next_steps=[r["next_step"] for r in changes],
            reviewers=[r["reviewer"] for r in changes],
            final=changes[-1]["result"]["reason"],
            blocked_notices=1,
            activations=0,
        ),
        assisted_cpu=dict(
            refused=old,
            granted=new,
            committed=first["step"] - 1,
            first=first["step"],
            last=final["step"],
            agreeing_ranks=len(first["proofs"]),
            activations=1,
            returned_ready=host,
            closed=restored["status"]["closed"],
        ),
        regression=site_regression(root),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(verify(parser.parse_args().root), indent=2))
