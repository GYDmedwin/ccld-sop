"""Audit a completed combined exercise from the collected evidence only."""

import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def workers(root, pids, proof, *, updates_expected=180, fault=True):
    meta = read(root / "manifest.json")
    both = []
    starts = [
        r
        for p in (root / "events").glob("*.jsonl")
        for r in rows(p)
        if r["kind"] == "process_start"
    ]
    assert len(starts) == len(set(pids)) == 2
    for rank, pid in enumerate(pids):
        (start,) = [r for r in starts if r["rank"] == rank]
        assert start["pid"] == pid == read(root / f"ready-{rank}.json")
        updates = [
            r for r in rows(root / f"worker-{rank}.jsonl") if r["event"] == "update"
        ]
        receipts = rows(root / "steps" / (start["instance"] + ".jsonl"))
        assert len(updates) == len(receipts) == updates_expected
        for i, (u, s) in enumerate(zip(updates, receipts), 1):
            assert u["step"] == s["iteration"] == i and s["skipped"] is False
            assert u["samples"] == s["consumed_samples"] == 6 * i
            assert u["worker_pid"] == s["pid"] == pid and u["rank"] == s["rank"] == rank
            assert all(s[k] == meta[k] for k in ("job", "attempt", "epoch"))
            assert s["instance"] == start["instance"]
        done = read(root / f"done-{rank}.json")
        assert (
            done == proof[rank]
            and done["pid"] == pid
            and done["step"] == updates_expected
        )
        assert done["state"] == updates[-1]["state"] and done["retired_by"] is None
        both.append(updates)
    for a, b in zip(*both):
        assert all(a[k] and a[k] == b[k] for k in ("gradient", "state"))
        assert sorted(a["indices"] + b["indices"]) == list(range(6))
    if fault:
        left, right = [rows(root / f"transport-{i}.jsonl")[0] for i in range(2)]
        assert left["seq"] == right["seq"] == 41 and left["digest"] == right["digest"]
        assert {left["event"], right["event"]} == {"peer_eof", "reconnected"}
    return dict(
        ranks=len(pids),
        matched_updates=len(both[0]),
        samples=both[0][-1]["samples"],
        final_state=proof[0]["state"],
    )


def audit(root, *, lost=False, pilot=False):
    events = rows(root / "events.jsonl")
    desk = read(root / "station/desk.json")
    log = (root / "site.log").read_text().splitlines()

    def one(kind, name=None):
        (row,) = [e for e in events if e["event"] == kind and e.get("name") == name]
        return row

    assert events[-1]["event"] == "finished_watch"
    first, final = one("first"), one("final")
    assert first["workers"] == final["workers"] and final["status"]["closed"]
    result = workers(root / "a", first["workers"], final["proof"])
    (key,) = first["cases"]
    assert list(desk["cases"]) == [key]
    case = desk["cases"][key]
    impacts = rows(root / "a/job-impact.jsonl")
    assert {r["operation"] for r in impacts} == {case["id"]}
    assert [r["revision"] for r in impacts] == list(range(1, case["revision"] + 1))
    assert case["action"] == "reroute" and case["result"] == "resumed"
    assert len([l for l in log if "SOP_SITE IMPACT " in l and case["id"] in l]) == len(
        impacts
    )
    phases = [
        e
        for e in events
        if e["event"] in ("advancing", "stalled", "unknown", "rejoined")
    ]
    if lost:
        assert (
            phases[0]["event"] == "unknown"
            and not phases[0]["record"]["offer"]["ready"]
        )
        phases = phases[1:]
    assert [e["event"] for e in phases] == [
        "advancing",
        "stalled",
        "unknown",
        "advancing",
        "rejoined",
        "advancing",
        "rejoined",
    ]
    assert all(
        e["record"]["owner"] == "site"
        and e["record"]["progress"] == e["event"]
        and not e["status"]["closed"]
        for e in phases
        if e["event"] != "rejoined"
    )
    steps = [e["record"]["common"] for e in phases]
    assert (
        0
        < steps[0]
        <= steps[1]
        == steps[2]
        < steps[3]
        <= steps[4]
        < steps[5]
        <= steps[6]
        < 180
    )
    handbacks = [e for e in phases if e["event"] == "rejoined"]
    assert len({e["link"]["boot"] for e in [first, *handbacks]}) == 3
    assert len({e["link"]["accepted"] for e in handbacks}) == 2
    assert len({e["record"]["incident"] for e in phases[:5]}) == 1
    assert (
        phases[5]["record"]["incident"]
        == phases[6]["record"]["incident"]
        != phases[0]["record"]["incident"]
    )
    for e in handbacks:
        if "case" in e:
            assert not e["case"]["closed"]
            assert e["case"]["pending"]["training"] == [key]
        r, l = e["record"], e["link"]
        t = r["offer"]
        assert (
            l["accepted"] == t["token"]
            and l["boot"] == t["candidate"] == r["owner"] == t["owner"]
        )
        assert t["floor"] <= l["common"] and t["hosts"] == ["v0001", "v0002"]
        assert l["duties"] == t["pending"] == {"training": [key]}
    assert read(root / "a/job-link.json")["common"] == 180
    assert all(w["owner"] == "terminal" for w in desk["supervision"].values())
    assert len(desk["terminal"]) == len(desk["supervision"]) == 4
    assert all(x["outcome"] == "completed" for x in desk["terminal"].values())
    notices = list(desk["deliveries"].values())
    inbox = [read(p) for p in (root / "station/inbox").rglob("*.json")]

    def notice_id(n):
        return tuple(n[k] for k in ("job", "channel", "kind", "reference", "revision"))

    assert sorted(map(notice_id, inbox)) == sorted(map(notice_id, notices))
    assert all(n["route"] == "inbox" for n in notices)
    users = [n for n in notices if n["channel"] == "user"]
    assert users and all(
        n["reference"] == case["id"] and n["kind"] == "impact" for n in users
    )
    assert len(set(map(notice_id, notices))) == len(notices)
    ops = [
        n for n in notices if n["job"] == first["job"] and n["channel"] == "operator"
    ]
    assert sorted(n["text"]["reason"] for n in ops) == [
        "manager_unavailable",
        "manager_unavailable",
        "stalled",
    ]
    result.update(
        event=key,
        revisions=len(impacts),
        performance=case["performance"],
        phases=[(e["event"], e["record"]["common"]) for e in phases],
        rejoined_at=[e["link"]["common"] for e in handbacks],
        confirmed_open_at_handback=sum("case" in e for e in handbacks),
        training_user_notices=len(users),
        training_operator_notices=len(ops),
    )
    transfers = {}
    assert len(desk["transfers"]) == 4
    for name, outcome in (
        ("a", "returned"),
        ("unused", "returned"),
        ("uncertain", "review"),
        ("applied", "confirmed"),
    ):
        path = root / name
        (req,) = [
            r["request"] for r in rows(path / "capacity.jsonl") if r["event"] == "move"
        ]
        job, k = req["job_id"], req["request_id"]
        transfer = desk["transfers"][job + "/" + k]
        marker = read(path / f"handover-{k}.json")
        assert transfer["target"] == "v0013" and marker["request"] == k
        entries = [l for l in log if "request=" + k in l]
        assert "status=DELIVERED" in entries[0]
        if name == "a":
            assert first["grant"]["request"] == k
            if lost:
                assert first["grant"] == dict(request=k, status="UNCONFIRMED")
            else:
                assert first["grant"]["new_host"] == "v0013"
            checked = one("live_return")
            assert (
                checked["record"]["outcome"] == outcome
                and checked["mono"] < handbacks[0]["mono"]
            )
        else:
            held, after = one("still_owned", name), one("reconcile", name)
            assert held["record"]["outcome"] == "observing" and held["request"] == k
            assert held["record"]["incident"] == after["record"]["incident"]
            assert (
                after["record"]["outcome"] == outcome
                and one("closed", name)["status"]["closed"]
            )
            checked = one(
                "terminal_return" if name == "uncertain" else "inspected", name
            )
        n = checked["verified"]
        assert (
            n["Comment"] == "SOP2/READY/0"
            and n["State"] == "IDLE"
            and n["GresUsed"].startswith("gpu:0")
        )
        if outcome == "returned":
            assert marker["action"] == "return" and transfer["status"] == "NO_CAPACITY"
            assert (
                len(entries) == 2
                and "status=NO_CAPACITY" in entries[1]
                and n["NodeName"] == "v0013"
            )
        elif outcome == "confirmed":
            assert transfer["released"] and transfer["status"] == "VERIFIED"
            assert (
                len(entries) == 3
                and "status=VERIFIED" in entries[1]
                and "SOP_SITE RELEASE" in entries[2]
            )
            assert (
                n["NodeName"] == transfer["source"]
                and after["allocation"] == marker["target"]
            )
            assert not checked["record"]["offer"]["ready"]
        else:
            assert transfer["returned"] and transfer["status"] == "DELIVERED"
            assert len(entries) == 2 and "SOP_SITE RETURN" in entries[1]
            assert after["allocation"] == sorted(req["retained"] + ["v0013"])
            assert not after["record"]["offer"]["ready"]
            (finish,) = [
                e for e in events if e["event"] == "finished" and e["key"] == name
            ]
            assert after["mono"] < finish["mono"] < checked["mono"]
            assert any(
                n["job"] == job and n["text"]["reason"] == "verify_handoff"
                for n in notices
            )
        transfers[name] = dict(action=outcome, rechecked=n["NodeName"])
    # Cross-check live, ordered transitions independently of the driver's snapshots.
    trace = (root / "controller.log").read_text().splitlines()

    def path_of(node):
        return [
            line.split(" after=")[1].split()[0]
            for line in trace
            if f"SOP_ASYNC state node={node} " in line
        ]

    grant = ["LEASED", "TRANSFERRING", "IN_USE"]
    inspection = ["SUSPECT", "CHECKING", "READY"]
    base = ["CHECKING", "READY"] + (grant + inspection) * 3 + grant + ["VERIFIED"]
    complete = any(r["event"] == "successor_return" for r in events)
    if complete:
        tail = one("successor_return")
        (finish,) = [
            r for r in events if r["event"] == "finished" and r["key"] == "applied"
        ]
        assert tail["mono"] > finish["mono"] and tail["returned"] == "v0013"
        assert (
            tail["verified"]["State"] == "IDLE"
            and tail["verified"]["Comment"] == "SOP2/READY/0"
        )
        assert path_of("v0013") == base + inspection
    elif lost and pilot:
        assert path_of("v0013") in (base, base + ["SUSPECT"])
    else:
        assert not lost and path_of("v0013") == base
    assert path_of("v0008") == ["IN_USE"] + inspection
    return dict(result, transfers=transfers, rechecks=4 + int(complete))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path, help="collected result/watch directory")
    print(json.dumps(audit(parser.parse_args().path), indent=2))
