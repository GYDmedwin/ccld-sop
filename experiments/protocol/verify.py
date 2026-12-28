"""Match observations by request and training generation, keeping their clocks separate."""

import argparse
import csv
import json
import subprocess
from collections import Counter, defaultdict
from io import StringIO
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from tools.controller_fixture import compile_controller
from experiments.q32.verify import pair
from experiments.q3_joint.verify import (
    ROOT,
    check_first_update,
    check_receipt,
    find,
    get,
    grouped,
    lifecycle,
    only,
    reference,
    rows,
)
from experiments.e0.verify import ORDER, GUARD_TWO
from experiments.eta.verify import ORDER as ETA_ORDER
from experiments.protocol import handover

OUT = ROOT.parent / "outputs"
MS = 1_000_000


def waves():
    for family, runs, count in (
        ("Q3-Joint", {"": ["live"]}, 4),
        ("E0", {**ORDER, **GUARD_TWO}, 3),
        ("ETA", ETA_ORDER, 4),
    ):
        for run, arms in runs.items():
            for arm in arms:
                for i in range(count):
                    yield OUT / f"CCLD-{family}" / run / "result" / arm / f"w{i}"


def restart_progress():
    base = OUT / "CCLD-Q1/evidence/result"
    old, new = [
        rows(base / part / "cm-history.jsonl") for part in ("interrupted", "resume")
    ]
    last = old[-1]["step_evidence"]["common_update"]
    load = next(x for x in new if x["input"] == "checkpoint_loaded")
    first = next(x for x in new if x["assessment"] == "PROGRESS_RESUMED")
    assert load["assessment"] == "MONITOR" and first["attempt"] != old[-1]["attempt"]
    assert first["first_after_load"] == first["step_evidence"]["common_update"]
    assert first["loaded"] == load["loaded"] < first["first_after_load"] <= last
    passed = next(x for x in new if (x["step_evidence"]["common_update"] or 0) > last)
    return dict(
        old=last,
        loaded=load["loaded"],
        first=first["first_after_load"],
        local_log=first["last_iter"],
        beyond=passed["step_evidence"]["common_update"],
    )


def check_move(d, log, plan, req):
    approved = only(log, "approved")
    assert approved["request"] == req["request_id"]
    assert approved["benefit"]["verdict"] == "replace"
    assert approved["benefit"]["from_step"] == plan["checkpoint"]
    assert (
        only(log, "move_delivery")["mono"]
        < approved["mono"]
        < only(log, "activate")["mono"]
    )
    post = pair(d / "next", reference(0))
    (old,) = {x["step"] for x in only(log, "retired")["last"]}
    assert old == max(pair(d, reference(0)))
    first = plan["checkpoint"] + 1
    proofs = only(log, "resumed")["proofs"]
    assert [x["rank"] for x in proofs] == list(range(len(plan["hosts"])))
    for rank, proof in enumerate(proofs):
        assert proof == get(d / f"next/proof-{rank}.json")
        assert all(proof[k] == plan[k] for k in ("attempt", "job", "epoch", "request"))
        assert proof["host"] == plan["hosts"][rank] and proof["step"] == first
        assert proof["pid"] == get(d / f"next/ready-{rank}.json")
        assert proof["state"] == reference(0)[first]["state"]
        assert proof["gradient"] == reference(0)[first]["gradient"]
    assert only(log, "release")["node"] == only(log, "move")["source"]
    assert max(post) == only(log, "complete")["step"]
    return old, first, post[first], post[old + 1], max(post)


def check_dp(d, log, plan, req):
    state = get(d / "state.json")
    raw = get(d / "first_commit.json")
    first = check_first_update(state, plan, raw)
    assert first == only(log, "resumed")["proof"] == only(log, "verified")["first"]
    end = get(d / "committed.json")
    assert end["coverage_ok"] and end["step"] >= first["step"]
    assert all(end[k] == raw[k] for k in ("request", "epoch", "attempt"))
    assert end["members"] == plan["members"]
    assert req["update"] == state["committed"] == first["step"] - 1
    at = max(p["update"]["commit_ns"] for p in raw["proofs"])
    return state["committed"], first["step"], at, at, end["step"]


def operation(d, job, origin, logtext, events):
    log = rows(d / "capacity.jsonl")
    (start,) = [
        x for x in log if x["event"] in ("submit", "move", "local", "survivors")
    ]
    req = start["request"]
    token = req["request_id"]
    assert req["job_id"] == job
    decisions = grouped(logtext, "decision", job)
    assert all(x["request"] == token for x in decisions)
    statuses = [x["status"] for x in decisions]
    stamps = {x["event"]: x["mono"] for x in log}
    path = {
        "submit": "public",
        "move": "move",
        "local": "private",
        "survivors": "shrink",
    }[start["event"]]
    grant = None
    readback = None
    if path == "move" and "cancel" in stamps:
        assert only(log, "cancel")["request"] == token and "activate" not in stamps
        assert decisions[-1]["reason"] == "cancelled" and "DELIVERED" not in statuses
        assert only(log, "complete")["epoch"] == req["epoch"]
        path = "withdrawn"
    elif path in ("public", "private", "move"):
        event = only(
            log,
            {"public": "readback", "private": "local", "move": "move_delivery"}[path],
        )
        receipt = event["receipt"]
        assert receipt["request"] == token
        if receipt["status"] == "DELIVERED":
            grant, readback = receipt["new_host"], event["mono"]
            if path == "private":
                assert receipt["local"] and not decisions
                assert set(receipt["allocation"]) == {*req["retained"], grant}
                assert receipt["job_receipt"]["JobId"] == job
            else:
                check_receipt(receipt, req, grant)
                assert statuses[:3] == ["QUEUED", "OFFER", "DELIVERED"]
                assert decisions[2]["node"] == grant
        else:
            assert receipt["status"] == statuses[-1] == "NO_CAPACITY"
            assert path == "public" and "activate" not in stamps
    activation = stamps.get("activate")
    if activation:
        plan = only(log, "activate")["plan"]
        assert plan["job"] == job and plan["request"] == token
        assert plan["attempt"] == req["attempt"]
        assert plan.get("new_epoch", plan.get("epoch")) == req["epoch"] + 1
        assert (readback and readback < activation) or path == "shrink"
        target = (
            plan["hosts"] if path == "move" else list(plan["rank_to_host"].values())
        )
        expected = set(req["retained"])
        if grant:
            expected.add(grant)
        if path == "move":
            expected.remove(start["source"])
        assert len(target) == len(expected) and set(target) == expected
    old = first = at = beyond = last = None
    resumed, verified = stamps.get("resumed"), stamps.get("verified")
    hold = stamps.get("escalated")
    if hold:
        h = get(d / "hold.json")
        assert h["request"] == token and not resumed and not verified
        assert not (d / "first_commit.json").exists()
        outcome = h["reason"]
        if grant:
            (pending,) = grouped(logtext, "unverified_return", job)
            assert pending["request"] == token and pending["node"] == grant
            assert outcome == "unconfirmed_first_commit" and activation < hold
            assert (
                only(rows(d / "timeline.jsonl"), "launch_blocked")["request"] == token
            )
        else:
            assert outcome == "capacity_exhausted" and not activation
    elif path == "withdrawn":
        assert not resumed and not verified
        outcome = "continued"
    else:
        outcome = "progress"
        proof = check_move if path == "move" else check_dp
        old, first, at, beyond, last = proof(d, log, plan, req)
        assert activation < at <= resumed < verified
        if path in ("public", "move"):
            assert statuses[-1] == "VERIFIED"
            assert only(log, "verified")["reply"] == f"VERIFIED:{token}:{grant}"
        if path == "move":
            assert verified < stamps["release"] < stamps["complete"]
    # Only a mandatory use has a controller demand to settle. A private
    # takeover has one too, even though it never entered the public queue.
    refill = idle = None
    if path in ("public", "private"):
        (demand,) = grouped(logtext, "demand", job)
        assert demand["request"] == token
        returns = grouped(logtext, "refill", job)
        if grant:
            (r,) = returns
            assert (r["request"], r["node"]) == (token, grant)
            refill = int(r["ms"]) * MS
            (idle,) = [
                x["mono"]
                for x in find(events, "check")
                if x["node"] == grant and readback < x["mono"] <= refill + MS
            ]
            assert (verified or hold) < idle < refill
        else:
            assert not returns
            (unserved,) = grouped(logtext, "unserved", job)
            assert unserved["request"] == token
    else:
        assert not grouped(logtext, "demand", job)
    final = find(events, "snapshot")[-1]["jobs"][d.name]
    assert final["JobState"] == "COMPLETED"

    def ts(t):
        return round((t - origin) / MS, 3) if t is not None else None

    return dict(
        trace=str(d.relative_to(OUT)),
        job=job,
        request=token,
        path=path,
        outcome=outcome,
        native_end=final["JobState"],
        node=grant,
        old_step=old,
        first_step=first,
        last_step=last,
        readback_ms=ts(readback),
        activate_ms=ts(activation),
        first_ms=ts(at),
        resumed_ms=ts(resumed),
        verified_ms=ts(verified),
        beyond_ms=ts(beyond),
        source_release_ms=ts(stamps.get("release")),
        hold_ms=ts(hold),
        idle_ms=ts(idle),
        refill_ms=ts(refill),
    )


def archive():
    result = []
    for folder in waves():
        events = rows(folder / "events.jsonl")
        control = (folder / "controller.log").read_text()
        ids, begin, _, _ = lifecycle(events, control, get(folder / "provision.json"))
        for key in ("h", "c", "a"):
            if key in ids:
                result.append(operation(folder / key, ids[key], begin, control, events))
    return result


def summarize(data):
    paths = defaultdict(list)
    for r in data:
        if r["outcome"] == "progress":
            paths[r["path"]].append(r)

    def interval(group, left, right):
        gaps = [r[right + "_ms"] - r[left + "_ms"] for r in group]
        return {f.__name__: round(f(gaps), 3) for f in (min, median, max)}

    m = paths["move"]
    return dict(
        waves=len({str(Path(r["trace"]).parent) for r in data}),
        operations=len(data),
        outcomes=dict(Counter(r["outcome"] for r in data)),
        progress={k: len(v) for k, v in paths.items()},
        resumed_to_verified_ms={
            k: interval(v, "resumed", "verified") for k, v in paths.items()
        },
        public_readback_to_resumed_ms=interval(paths["public"], "readback", "resumed"),
        move_verified_to_new_progress_ms=interval(m, "verified", "beyond"),
        moves_replaying_at_first=sum(r["first_step"] <= r["old_step"] for r in m),
        moves_verified_before_new_progress=sum(
            r["verified_ms"] < r["beyond_ms"] for r in m
        ),
        moves_source_returned_before_new_progress=sum(
            r["source_release_ms"] < r["beyond_ms"] for r in m
        ),
        refill_without_progress=sum(
            r["refill_ms"] is not None and r["first_ms"] is None for r in data
        ),
    )


def native():
    with TemporaryDirectory() as tmp:
        exe = compile_controller(Path(tmp), "protocol")
        checks = [
            json.loads(line)
            for line in subprocess.check_output([exe], text=True).splitlines()
        ]
    assert [x["case"] for x in checks] == [
        "serial",
        "late_pass",
        "late_fail",
        "late_review",
        "move",
    ]
    return checks


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = archive()
    summary = dict(
        archive=summarize(data),
        restart=restart_progress(),
        controller_fixture=native(),
        manager_fixture=handover.run(),
    )
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=data[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    # Historical execution and deliberately vulnerable receivers are immutable.
    before = json.loads((ROOT / "results/protocol.json").read_text())
    for key in ("archive", "restart"):
        assert before[key] == summary[key]
    assert (ROOT / "results/protocol.csv").read_text() == output.getvalue()
    dest = ROOT / "results/protocol-fixed.json"
    value = json.dumps(summary, indent=2) + "\n"
    if args.write:
        dest.write_text(value)
    elif dest.read_text() != value:
        raise AssertionError(f"replay mismatch in {dest}")
    print("Protocol", summary["archive"])
