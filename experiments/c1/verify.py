"""Verify controller receipts, actual training continuity and return inspections."""

import argparse
from collections import Counter
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def one(events, event):
    (row,) = [x for x in events if x["event"] == event]
    return row


def records(log, kind):
    return [
        dict(
            v.split("=", 1)
            for v in line.split("SOP_ASYNC " + kind + " ")[1].split()
            if "=" in v
        )
        for line in log.splitlines()
        if "SOP_ASYNC " + kind + " " in line
    ]


def verify_job(folder, offers, strict):
    source = read(folder / "allocation.json")
    key = source["job"]
    ep = source.get("epoch", 0)
    log = rows(folder / "capacity.jsonl")
    movable = len(source["hosts"]) == 2
    submit = one(log, "move" if movable else "submit")
    req = submit["request"]
    ticket = req["request_id"]
    assert (req["job_id"], req["epoch"], req["attempt"], req["minimum"]) == (
        key,
        ep,
        source["attempt"],
        int(not movable),
    )
    delivery = one(log, "move_delivery" if movable else "readback")
    approved = delivery["receipt"]
    host = approved["new_host"]
    assert (approved["status"], approved["request"]) == ("DELIVERED", ticket)
    assert host not in source["hosts"] and host in approved["allocation"]
    offer = offers[ticket]
    assert offer["node"] == host and offer["job"] == key
    activate = one(log, "activate")
    resume = one(log, "resumed")
    verified = one(log, "verified")
    assert verified["reply"] == f"VERIFIED:{ticket}:{host}"
    assert (
        submit["mono"]
        < delivery["mono"]
        < activate["mono"]
        < resume["mono"]
        < verified["mono"]
    )
    summary = dict(
        job=key,
        epoch=ep,
        old=source["hosts"][1],
        new=host,
        request=ticket,
        offer_ms=int(offer["elapsed_ms"]),
        delivery_ms=round((delivery["mono"] - submit["mono"]) / 1e6, 1),
    )
    if not movable:
        first, last = (
            read(folder / f"{name}.json") for name in ("first_commit", "committed")
        )
        assert first["request"] == last["request"] == ticket and last["coverage_ok"]
        assert first["attempt"] == last["attempt"] == req["attempt"]
        assert first["step"] == req["update"] + 1 <= last["step"]
        proofs = first["proofs"]
        assert sorted(p["active"]["rank"] for p in proofs) == [0, 1, 2]
        assert (
            next(p["active"]["host"] for p in proofs if p["active"]["rank"] == 1)
            == host
        )
        assert {p["update"]["step"] for p in proofs} == {first["step"]}
        assert len({p["update"]["state"] for p in proofs}) == 1
        return dict(summary, first=first["step"], last=last["step"])

    nxt = folder / "next"
    plan = activate["plan"]
    loaded = read(nxt / "allocation.json")
    assert all(loaded[k] == value for k, value in plan.items())
    assert (loaded["request"], loaded["attempt"], loaded["epoch"], loaded["job"]) == (
        ticket,
        req["attempt"],
        ep + 1,
        key,
    )
    assert loaded["hosts"] == [source["hosts"][0], host]
    remove = one(log, "release")
    assert (
        verified["mono"] < remove["mono"]
        and remove["node"] == submit["source"] == summary["old"]
    )
    assert remove["kept"]["JobId"] == key and remove["kept"]["NumNodes"] == "2"
    checkpoint = loaded["checkpoint"]
    base = source.get("checkpoint", 0)
    assert base < checkpoint <= activate["common"]
    assert submit["work"]["remaining"] == source["updates"] - req["update"]
    assert submit["work"]["typical_pause_ms"] > 12000
    repairs = [
        one(rows(folder / f"transport-{i}.jsonl"), name)
        for i, name in enumerate(("peer_eof", "reconnected"))
    ]
    assert {x["seq"] for x in repairs} == {base + 41}
    assert len({x["digest"] for x in repairs}) == 1
    assert max(x["mono"] for x in repairs) < submit["mono"]
    updates = []
    for rank in (0, 1):
        old = rows(folder / f"worker-{rank}.jsonl")
        new = rows(nxt / f"worker-{rank}.jsonl")
        restored = one(new, "restored")
        proof = read(nxt / f"proof-{rank}.json")
        assert proof in resume["proofs"] and proof["request"] == ticket
        assert proof["rank"] == rank and proof["host"] == loaded["hosts"][rank]
        assert proof["step"] == checkpoint + 1 and restored["step"] == checkpoint
        prior, fresh = [
            {
                x["step"]: (x["state"], x["gradient"])
                for x in entries
                if x["event"] == "update"
            }
            for entries in (old, new)
        ]
        assert restored["state"] == prior[checkpoint][0]
        assert fresh[checkpoint + 1] == (proof["state"], proof["gradient"])
        assert all(prior[i] == fresh[i] for i in prior.keys() & fresh.keys())
        if strict:
            assert list(prior) == list(range(base + 1, max(prior) + 1))
        assert list(fresh) == list(range(checkpoint + 1, max(fresh) + 1))
        updates.append((prior, fresh))
    assert updates[0] == updates[1]
    return dict(
        summary,
        fault=base + 41,
        checkpoint=checkpoint,
        first=checkpoint + 1,
        replay=max(updates[0][0]) - checkpoint,
        last=max(updates[0][1]),
    )


def verify(root, incomplete=False):
    joint = root / "result/joint"
    ctl = (joint / "controller.log").read_text()
    events = rows(joint / "events.jsonl")
    jobs = one(events, "waiting")["jobs"]
    assert set(jobs) == set("aceh") and all(
        j["Comment"].startswith("QUEUED:") for j in jobs.values()
    )
    assert [x["key"] for x in events if x["event"] == "interrupt_queued"] == ["c", "h"]
    decisions = records(ctl, "decision")
    orders = [d for d in decisions if d["status"] == "OFFER"]
    offers = {x["request"]: x for x in orders}
    assert len(offers) == len(orders) == 5
    assert [x["job"] for x in orders[:2]] == [jobs[k]["JobId"] for k in "hc"]
    assert [x["tier"] for x in records(ctl, "minimum")] == ["3", "1"]
    assert len({d["node"] for d in orders[2:4]}) == 2
    for ticket, grant in offers.items():
        trail = [d for d in decisions if d["request"] == ticket]
        assert [d["status"] for d in trail] == [
            "QUEUED",
            "OFFER",
            "DELIVERED",
            "VERIFIED",
        ]
        assert all(d["node"] == grant["node"] for d in trail[1:])
    fits = {
        (d["ready"], d["fit"]) for d in records(ctl, "moves") if d["requests"] == "2"
    }
    assert {("1", "0"), ("2", "1")} <= fits
    comparisons = records(ctl, "compare")
    assert len(comparisons) == 3 and all(
        x["gain"] == "0" and x["winner"] == x["move"] for x in comparisons
    )
    done = {
        name: verify_job(joint / name, offers, not incomplete)
        for name in ("c", "h", "a", "e", "a/next")
    }
    assert {done[j]["request"] for j in ("a", "e")} == {
        d["request"] for d in orders[2:4]
    }
    assert done["a"]["new"] == done["a/next"]["old"]
    review = read(joint / "a/next/referral.json")
    assert review["review"]["status"] == "inspect_on_return"
    assert review["event"]["hardware"][0]["host"] == done["a"]["new"]
    assert done["a/next"]["last"] == done["e"]["last"] == 416
    final = [
        read(joint / name / f"done-{rank}.json")
        for name in ("a/next/next", "e/next")
        for rank in (0, 1)
    ]
    assert {x["step"] for x in final} == {416} and len({x["state"] for x in final}) == 1
    returns = [x for x in events if x["event"] == "return_pass"]
    assert all(
        x["state"] == "IDLE" and x["used"].split("(")[0] == "gpu:0" for x in returns
    )
    assert len({x["generation"] for x in returns}) == len(returns)
    assert done["a"]["new"] in {x["node"] for x in returns}
    if not incomplete:
        assert (root / "outer.exit").read_text().strip() == "0"
        assert (root / "accounting.txt").read_text().startswith("COMPLETED|")
        assert "ASYNC_COMPLETE" in (root / "result/build-run.log").read_text()
        closed = one(events, "closed")
        assert len(closed["used"]) == 13 and set(closed["used"].values()) == {"gpu:0"}
        for value in closed["managed"].values():
            if value != "SOP2/READY/0":
                assert value == "SOP2/READY/0/"+review["review"]["ticket"]+"/port_error/sim_rdma0:1/"+str(review["review"]["finding"]["observed_ns"])
        assert all(j["JobState"] == "COMPLETED" for j in closed["jobs"].values())
        expected = [v["new"] for v in done.values()] + [
            done[k]["old"] for k in ("a", "e")
        ]
        assert Counter(x["node"] for x in returns) == Counter(expected)
    return dict(
        verified_closed=not incomplete,
        grants=done,
        returns=len(returns),
        gres=records(ctl, "gres"),
        blocked=[x for x in events if x["event"] == "return_blocked"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--incomplete", action="store_true", help="diagnose partial logs only"
    )
    args = parser.parse_args()
    print(json.dumps(verify(args.run, args.incomplete), indent=2))
