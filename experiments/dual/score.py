"""Audit native deliveries first. Estimate useful work only in the offline scorer."""

import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.dual.package import ARCHIVE, CASES, load, rows, one

HORIZON = 120
TOKENS = 512
A_STEPS = 448
B_STEPS = A_STEPS * 4


def matching(lines, kind, **keys):
    found = []
    for line in lines:
        marker = "SOP_ASYNC " + kind + " "
        if marker in line:
            d = dict(
                w.split("=", 1) for w in line.split(marker, 1)[1].split() if "=" in w
            )
            if all(d.get(k) == str(v) for k, v in keys.items()):
                found.append(d)
    return found


def unique(lines, kind, **keys):
    (row,) = matching(lines, kind, **keys)
    return row


def validate_chain(directory, case, ref):
    name, delay = case.split("-")
    delay = int(delay)
    path = directory / case
    run = load(path / "trial.json")
    assert run["case"] == case
    log = (path / "controller.log").read_text().splitlines()
    unique(log, "config", budget=1, guard=int(name == "guard"))
    assert "Gres=gpu:8" in (path / "slurm.conf").read_text()
    old = name == "legacy"
    cap = path / "before-capacity.jsonl"
    for entry in rows(cap):
        assert entry["event"] not in {"hold", "abandon", "failed"}
    quote = one(cap, "quote")
    assert quote["request"]["minimum"] == 0
    assert quote["request"]["update"] == 89
    b = run["benefit"]
    assert b["from_step"] == 89 and b["window"] == [58, 89]
    assert b["remaining_tokens"] == A_STEPS * TOKENS and b["redo_now_tokens"] == 0
    assert math.isclose(b["saved_s"], ref["cm_saved_s"], abs_tol=1e-9)
    assert math.isclose(b["conservative_saved_s"], ref["cm_safe_s"], abs_tol=1e-9)
    assert run["submitted"] == (not old)
    moves = matching(log, "price", job=run["job"])
    assert len(moves) == int(not old)
    if moves:
        cid = one(cap, "move")["request"]["request_id"]
        assert cid == moves[0]["request"]
        assert moves[0]["left"] == "448" and moves[0]["redo"] == "0"
        typical = unique(log, "typical", job=run["job"], request=cid)
        assert typical["basis_ms"] == moves[0]["basis_ms"]
    t = run["branch_ns"]
    moved = run["plan"]["action"] == "REPLACE"
    assert moved == (name == "dual")
    a, bhosts = run["allocations"]
    assert len(a) == len(bhosts) == 2 and not set(a) & set(bhosts)
    record = dict(
        case=case,
        delay_s=delay,
        policy=name,
        a_move=moved,
        gate_s=(t - run["started_ns"]) / 1e9,
        typical_s=b["saved_s"],
        conservative_s=b["conservative_saved_s"],
        a_finish_s=ref["move_s" if moved else "stay_s"],
    )
    if moved:
        assert run["grant"]["new_host"] == "v0005" and a == ["v0001", "v0005"]
        decision = unique(
            log, "dual", job=run["job"], request=cid, basis="typical", eligible=1
        )
        assert int(decision["stay_us"]) > int(decision["move_us"])
        assert run["grant"]["request"] == run["plan"]["request"] == cid
        assert one(cap, "move_delivery")["mono"] < one(cap, "approved")["mono"] <= t
        proof = one(cap, "resumed")["proof"]
        assert (
            proof["request"] == cid and proof["first"] == 90 and proof["loaded"] == 89
        )
        assert proof["digests_checked"] and len(set(proof["instances"])) == 16
        assert (
            t
            < one(cap, "resumed")["mono"]
            < one(cap, "verified")["mono"]
            < one(cap, "release")["mono"]
        )
        review = run["review"]
        assert review["host"] == run["source"] == "v0002"
        assert run["released_ns"] <= review["start_ns"] < review["submit_ns"]
        assert run["resumed_ns"] - t >= round(1e9 * ref["branch_to_common_s"])
        unique(
            log,
            "decision",
            job=run["job"],
            request=cid,
            status="VERIFIED",
            node="v0005",
        )
        transitions = matching(log, "state", node="v0002")
        states = [e["after"] for e in transitions]
        assert states[:4] == ["IN_USE", "SUSPECT", "CHECKING", "READY"]
        assert transitions[3]["reason"] == "PASS"
        record.update(
            meta_s=(int(decision["stay_us"]) - int(decision["move_us"])) / 1e6,
            a_ready_submit_s=(review["submit_ns"] - t) / 1e9,
            a_ready_readback_s=(review["done_ns"] - t) / 1e9,
            a_resume_s=(run["resumed_ns"] - t) / 1e9,
        )
    else:
        assert a == ["v0001", "v0002"] and not run["grant"]
        assert not matching(log, "decision", job=run["job"], status="OFFER")
        assert b["verdict"] == ("no_robust_gain" if old else "optional_gain")
    rigid = run["rigid"]
    if not delay:
        assert rigid is None and bhosts == ["v0003", "v0004"]
        return record
    assert rigid["job"] == run["peer"]
    req = rigid["request"]
    unique(log, "need", job=run["peer"], request=req)
    assert rigid["review"] == "NORMAL" and rigid["failed"] == "v0004"
    target = "v0002" if moved else "v0005"
    assert bhosts == rigid["allocation"] == sorted(["v0003", target])
    assert rigid["new_host"] == target
    offer = unique(
        log, "decision", job=run["peer"], request=req, status="OFFER", node=target
    )
    unique(
        log, "decision", job=run["peer"], request=req, status="VERIFIED", node=target
    )
    stamps = [
        rigid[k + "_ns"] for k in ("fault", "submit", "delivery", "resumed", "verified")
    ]
    assert t + delay * 10**9 <= stamps[0] and all(
        x < y for x, y in zip(stamps, stamps[1:])
    )
    if moved:
        assert stamps[2] >= review["submit_ns"]
        assert (stamps[1] < review["submit_ns"]) == (delay < 40)
        assert states[4:] == ["LEASED", "TRANSFERRING", "IN_USE", "VERIFIED"]
    record.update(
        b_fault_s=(stamps[0] - t) / 1e9,
        b_target=target,
        b_request_s=(stamps[1] - t) / 1e9,
        b_delivery_s=(stamps[2] - t) / 1e9,
        b_queue_s=int(offer["elapsed_ms"]) / 1e3,
        b_wait_s=(stamps[2] - stamps[1]) / 1e9,
        b_outage_to_delivery_s=(stamps[2] - stamps[0]) / 1e9,
    )
    rb = path / "rigid-capacity.jsonl"
    assert [
        one(rb, event)["mono"]
        for event in ("submit", "readback", "resumed", "verified")
    ] == stamps[1:]
    proof = one(rb, "resumed")["proof"]
    assert proof["request"] == req and proof["loaded"] == 1 and proof["first"] == 2
    assert len(set(proof["instances"])) == 16 and set(proof["hosts"]) == set(bhosts)
    assert one(rb, "readback")["receipt"]["allocation"] == bhosts
    assert one(rb, "verified")["reply"] == f"VERIFIED:{req}:{target}"
    assert one(rb, "reinspected")["status"] == "NORMAL"
    assert record["b_wait_s"] == rigid["wait_s"]
    return record


def project(record, ref, horizon=HORIZON):
    """Unique step equivalents. Timing metadata here never enters a CM."""
    rate = ref["move_steady_tps"] / TOKENS
    stall = 0
    if record["delay_s"]:
        stall = record["b_outage_to_delivery_s"] + ref["branch_to_common_s"]
    a = record["a_finish_s"]
    assert horizon >= a and horizon >= record.get("b_fault_s", 0) + stall
    b = math.floor((horizon - stall) * rate)
    assert b > 0
    # Two explicit end conditions, never count a free node as productive.
    residual = math.floor((horizon - a) * rate)
    makespan = max(a, B_STEPS / rate + stall)
    assert B_STEPS / rate > record.get("b_fault_s", 0)
    return dict(
        b_stall_model_s=stall,
        b_steps=b,
        a_steps=A_STEPS,
        successor_steps=residual,
        idle_tps=(A_STEPS + b) * TOKENS / horizon,
        busy_tps=(A_STEPS + b + residual) * TOKENS / horizon,
        fixed_s=makespan,
        fixed_tps=(A_STEPS + B_STEPS) * TOKENS / makespan,
    )


def summarize(data):
    result = []
    for name in ("dual-0", "dual-5", "guard-5", "dual-35", "dual-45"):
        a = data[name]
        base = data["legacy-" + str(a["delay_s"])]
        row = dict(case=name, a_gain_s=base["a_finish_s"] - a["a_finish_s"])
        if a["delay_s"]:
            row.update(
                wait_old_s=base["b_wait_s"],
                wait_new_s=a["b_wait_s"],
                wait_delta_s=a["b_wait_s"] - base["b_wait_s"],
                b_delay_delta_s=a["b_outage_to_delivery_s"]
                - base["b_outage_to_delivery_s"],
            )
        for key in ("idle", "busy", "fixed"):
            x, y = base[key + "_tps"], a[key + "_tps"]
            row.update(
                {
                    key + "_old_tps": x,
                    key + "_new_tps": y,
                    key + "_pct": 100 * (y / x - 1),
                }
            )
        row["net_healthy_s"] = row["a_gain_s"] - row.get("b_delay_delta_s", 0)
        result.append(row)
    return result


def sensitivity(data, ref):
    # Change only the scoring assumptions. Replay never changes the selected actions.
    for horizon, restart, gate in [
        (90, "measured_proxy", False),
        (120, "measured_proxy", False),
        (180, "measured_proxy", False),
        (120, "immediate", False),
        (120, "measured_proxy", True),
    ]:
        timing = ref if restart == "measured_proxy" else dict(ref, branch_to_common_s=0)
        outcomes = {}
        for name, original in data.items():
            row = dict(original)
            if gate:
                # Count the measured time spent asking and accepting the grant.
                # B keeps training until the prescribed offset from A's branch.
                row["a_finish_s"] += row["gate_s"]
                if row["delay_s"]:
                    row["b_fault_s"] += row["gate_s"]
            outcomes[name] = dict(row, **project(row, timing, horizon))
        for pair in summarize(outcomes):
            yield dict(horizon_s=horizon, restart=restart, include_gate=gate, **pair)


def dump(path, records):
    records = list(records)
    names = list(dict.fromkeys(k for r in records for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, names, lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def probes(folder, ref):
    directory = folder / "repeat/run/result"
    result = []
    for scenario in ("alone", "ordinary", "need"):
        current = directory / scenario
        log = (current / "controller.log").read_text().splitlines()
        probe = load(current / "probe.json")
        req = probe["request"]
        unique(log, "price", request=req, step=89, left=448)
        unique(log, "typical", request=req)
        assert probe["original"][1] == ["v0001", "v0002"]
        assert math.isclose(probe["estimate"]["saved_s"], ref["cm_saved_s"])
        unique(log, "decision", request=req, status="QUEUED")
        unique(
            log, "state", node="v0005", before="CHECKING", after="READY", reason="PASS"
        )
        if scenario == "alone":
            unique(log, "dual", request=req, basis="typical", eligible=1)
            unique(log, "decision", request=req, node="v0005", status="OFFER")
            assert probe["status"] == "OFFER"
        else:
            assert probe["status"] == "QUEUED"
            assert not matching(log, "decision", request=req, status="OFFER")
            if scenario == "ordinary":
                unique(log, "dual", request=req, basis="conservative", eligible=0)
                unique(log, "lend", job=probe["ordinary"], node="v0005")
                native, host = probe["ordinary_receipt"]
                assert native["JobState"] == "RUNNING" and host == ["v0005"]
            else:
                peer = probe["rigid"]
                unique(
                    log,
                    "decision",
                    request=peer["request"],
                    node="v0005",
                    status="VERIFIED",
                )
                assert (
                    peer["allocation"] == ["v0003", "v0005"]
                    and peer["review"] == "NORMAL"
                )
    for case in ("legacy-5", "guard-5", "dual-5"):
        row = validate_chain(directory, case, ref)
        result.append(dict(row, **project(row, ref)))
    dump(folder / "repeat.csv", result)


def score(folder):
    (ref,) = (
        r
        for r in load(ARCHIVE / "results.json")
        if r["remaining_after_decision"] == 448
    )
    assert ref["checkpoint_matches"] and ref["final_matches"]
    assert ref["experiment"]["stay"]["policy_budget"] == 448
    assert ref["experiment"]["move"]["arm"] == "truncate"
    raw = folder / "run"
    assert (raw / "outer.exit").read_text().strip() == "0"
    assert all(
        x in (raw / "control.log").read_text()
        for x in (
            "CHECKED_IDLE_TWICE",
            "PROBE_ACCOUNTED",
            "PARENT_STILL_RUNNING",
            "RESERVE_OK",
        )
    )
    accounting = (raw / "accounting.txt").read_text()
    assert accounting.startswith("COMPLETED|") and "gres/dcu" not in accounting
    data = {}
    for case in CASES:
        row = validate_chain(raw / "result", case, ref)
        data[case] = dict(row, **project(row, ref))
    combined = summarize(data)
    if (folder / "repeat").exists():
        probes(folder, ref)
    dump(folder / "sensitivity.csv", sensitivity(data, ref))
    dump(folder / "trials.csv", list(data.values()))
    dump(folder / "pairs.csv", combined)
    (folder / "summary.json").write_text(
        json.dumps(
            dict(
                horizon_s=HORIZON,
                tokens_per_update=TOKENS,
                healthy_tps=ref["move_steady_tps"],
                b_restore_model_s=ref["branch_to_common_s"],
                fixed_b_steps=B_STEPS,
                reference=ref["attempts"],
                pairs=combined,
            ),
            indent=2,
        )
        + "\n"
    )
    for row in combined:
        print(
            row["case"],
            *(
                round(row.get(k, 0), 3)
                for k in (
                    "wait_old_s",
                    "wait_new_s",
                    "idle_pct",
                    "busy_pct",
                    "fixed_pct",
                    "net_healthy_s",
                )
            ),
        )


if __name__ == "__main__":
    score(Path(sys.argv[1]))
