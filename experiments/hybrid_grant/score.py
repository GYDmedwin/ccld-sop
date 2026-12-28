"""Join measured training outcomes to one pre-execution CM decision per pair."""

import argparse
import csv
import hashlib
import tarfile
from dataclasses import asdict
import json
from math import isclose
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ccld_sop.benefit import Rates, compare, estimate, estimate_pause
from ccld_sop.opportunity import Work
from experiments.hybrid_grant import audit
from experiments.hybrid_grant.paired import metrics
from experiments.one_side.verify import load, lines, one


def forecast(b, prior):
    n = b["remaining_tokens"]
    assert n > 0 and b["tokens_per_update"] == 512 and n % 512 == 0
    assert b["from_step"] == 89 and b["window"] == [58, 89]
    assert b["ready_in_s"] == b["redo_now_tokens"] == 0
    rates = Rates(**b["rates"])
    f = estimate(rates.before, [(r["before_tps"], r["after_tps"]) for r in prior])
    p = estimate_pause(
        b["init_s"], [(r["pause_s"], r["restart_init_s"]) for r in prior]
    )
    assert asdict(f) == b["forecast"] and asdict(p) == b["handover"]
    comp = compare(rates, n, 0, p.typical, 0, f, slow_pause_s=p.slow)
    assert all(b[k] == v for k, v in asdict(comp).items())
    # The production comparator short-circuits if just pausing already loses.
    # Retain the null, and show the separately reconstructed signed margin.
    move = p.typical + n / f.typical
    safe = min(n / rates.current - move, n / rates.fast_window - p.slow - n / f.low)
    if comp.saved_s is None:
        assert b["verdict"] == "too_late" and comp.stay_s <= p.typical
    else:
        assert isclose(comp.switch_s, move) and isclose(comp.conservative_saved_s, safe)
    assert comp.worthwhile == (safe > 0)
    return dict(
        cm_verdict=b["verdict"],
        cm_stay_s=comp.stay_s,
        cm_move_s=move,
        cm_pause_s=p.typical,
        cm_after_tps=f.typical,
        cm_raw_saved_s=comp.saved_s,
        cm_saved_s=comp.stay_s - move,
        cm_safe_s=safe,
        cm_wants_move=comp.worthwhile,
        cm_critical_steps=p.typical / (512 / rates.current - 512 / f.typical),
        safe_critical_steps=p.slow / (512 / rates.fast_window - 512 / f.low),
    )


def native(base, chain, b):
    rpc = lines(base / "slurm/rpc.jsonl")
    run = load(base / "slurm/initial.json")["run"]
    assert all(x["run"] == run and "error" not in x for x in rpc)
    (move,) = [x for x in rpc if x["op"] == "move"]
    (quote,) = [x for x in rpc if x["op"] == "quote"]
    req, source, work, budget = move["args"]
    assert req["update"] == 89 and source == "v0002" and budget == 30000
    assert (
        quote["result"]["candidate"] == "v0003" and quote["result"]["ready_in_s"] == 0
    )
    assert quote["end"] <= move["start"]
    assert req["attempt"] == b["plan"]["attempt"] and req["epoch"] == 0
    assert req["retained"] == ["v0001", "v0002"] and req["minimum"] == 0
    assert Work(**work) == Work.from_estimate(89, b["benefit"])
    cid = req["request_id"]
    quoted = quote["result"]["request"]
    assert quote["args"] == [quoted] and quoted["request_id"] != cid
    assert dict(quoted, request_id=cid) == req
    assert all(x["args"] == [req] for x in rpc if x["op"] in ("status", "cancel"))
    cap = lines(base / "auto1/capacity.jsonl")
    assert one(cap, "quote")["request"]["request_id"] == quoted["request_id"]
    if "quote_id" in b["benefit"]:
        assert b["benefit"]["quote_id"] == quoted["request_id"]
    assert not (base / "auto1/hold.json").exists()
    log = (base / "slurm/controller.log").read_text().splitlines()

    def rows(name):
        tag = "SOP_ASYNC " + name + " "
        for s in log:
            if tag in s and "request=" + cid + " " in s:
                yield dict(re.findall(r"(\w+)=([^\s]+)", s.split(tag, 1)[1]))

    (price,) = list(rows("price"))
    rec = next(iter(rows("uncontested")), None)
    grant = rec is not None
    if not grant:
        rec = next(rows("nonpositive"))
    for a, key in (
        ("step", "update"),
        ("left", "remaining"),
        ("redo", "replay"),
        ("fast_us", "fast_us"),
        ("stay_us", "stay_us"),
        ("pause", "pause_ms"),
    ):
        assert int(price[a]) == work[key]
    age = (int(rec["ms"]) - int(price["basis_ms"])) * 1000
    assert age == int(rec["age_us"]) >= 0
    assert rec["node"] == "v0003"
    stay = max(0, work["remaining"] * work["stay_us"] - age)
    swap = (work["remaining"] + work["replay"]) * work["fast_us"] + 1000 * work[
        "pause_ms"
    ]
    assert stay == int(rec["stay_us"]) and swap == int(rec["move_us"])
    assert grant == (stay > swap)
    states = [x["result"] for x in rpc if x["op"] == "status"]
    assert states and ("OFFER" in states) == grant
    diag = [e for e in chain if e["event"] == "comparison_request"]
    if diag:
        assert len(diag) == 1 and diag[0]["request"] == cid
        assert not any(x["event"] == "move" for x in cap)
        assert one(chain, "cm_choice")["mono"] < diag[0]["mono"] < move["start"]
        result = one(chain, "comparison_result")
        assert result["request"] == cid and result["status"] == states[-1]
    else:
        assert move["end"] < one(chain, "cm_choice")["mono"]
        assert one(cap, "move")["request"]["request_id"] == cid
    return dict(
        meta_mode="diagnostic" if diag else "allocation",
        meta_grant=grant,
        meta_stay_s=stay / 1e6,
        meta_move_s=swap / 1e6,
        meta_saved_s=(stay - swap) / 1e6,
        meta_pause_s=work["pause_ms"] / 1000,
        meta_request=cid,
    )


def decision(d, n, stay):
    base = d / "result/node-0"
    ledger = lines(base / "chain.jsonl")
    exp = one(ledger, "experiment")
    assert exp["arm"] == "auto" and exp["policy_budget"] == exp["remaining"] == n
    b = load(base / "auto1/sealed.json")
    choice = one(ledger, "cm_choice")
    assert b["plan"] == choice["plan"] and b["benefit"] == choice["benefit"]
    assert (
        b["health"]["training"] == "degraded"
        and b["benefit"]["remaining_tokens"] == 512 * n
    )
    assert b["plan"]["action"] == ("CONTINUE" if stay else "REPLACE")
    assert b["plan"]["attempt"] == load(base / "auto1/manifest.json")["attempt"]
    assert not any(e["event"] == "veto" for e in ledger)
    cm = forecast(b["benefit"], b["profile"]["history"])
    meta = native(base, ledger, b)
    if not stay:
        assert meta["meta_grant"] and b["plan"]["request"] == meta["meta_request"]
    return dict(
        **cm,
        **meta,
        action="stay" if stay else "move",
        same_direction=cm["cm_wants_move"] == meta["meta_grant"],
    )


def verify_stay(d, n):
    base = d / "result/node-0"
    chain = lines(base / "chain.jsonl")
    exp = one(chain, "experiment")
    sealed = load(base / "auto1/sealed.json")
    assert exp["remaining"] == exp["policy_budget"] == n
    assert sealed["benefit"]["remaining_tokens"] == n * 512
    assert (
        sealed["plan"]
        == one(chain, "continued")["plan"]
        == one(chain, "cm_choice")["plan"]
    )
    assert sealed["plan"]["action"] == "CONTINUE" and sealed["grant"] is None
    rpc = lines(base / "slurm/rpc.jsonl")
    assert all(
        x["op"] not in ("readback", "acknowledge", "release") and "error" not in x
        for x in rpc
    )
    assert sum(x["op"] == "cancel" for x in rpc) == 1
    state = load(base / "slurm/final.json")
    assert state["job"][1] == ["v0001", "v0002"]
    assert state["nodes"]["v0003"]["State"] == "IDLE"
    assert state["nodes"]["v0003"]["Comment"] == "SOP2/READY/0"
    assert all(
        check in (d / "control.log").read_text()
        for check in ("PARENT_STILL_RUNNING", "COMPLETED")
    )
    for k in (0, 1):
        ack = load(d / f"result/out-{k}-0")
        assert ack["op"] == "train" and len(ack["instances"]) == 8
        for key in ("preflight", "idle"):
            audit.check_idle(ack[key])
    if one(chain, "experiment")["arm"] == "stay":
        veto = one(chain, "veto")
        assert (
            veto["status"] == "OFFER" and veto["mono"] < one(chain, "continued")["mono"]
        )
        val = native(base, chain, sealed)
        assert val["meta_grant"] and veto["request"] == val["meta_request"]


def result(stay, move, n):
    data = metrics(stay, move, n + 89)
    if not (
        data["checkpoint_matches"]
        and data["final_matches"]
        and data["different_loss_records"] == 0
    ):
        raise ValueError(
            f"mismatched training outcomes at {n} steps; inspect paired.py diagnostics"
        )
    arms = data["experiment"]
    assert arms["stay"]["arm"] in ("auto", "stay")
    assert arms["move"]["arm"] in ("auto", "truncate")
    auto = arms["stay"]["arm"] == "auto"
    assert auto == (arms["move"]["arm"] == "truncate")
    verify_stay(stay, n)
    checks = audit.audit(move, total=n + 89)
    data["move_control"] = audit.verify_control(move, checks)
    data["move_review"] = audit.verify_review(move, checks, True)
    audit.verify_outer(move, checks)
    score = decision(stay if auto else move, n, auto)
    data.update(score)
    gain = data["saved_s"]
    observed = data["saved_from_update89_s"]
    for key in ("cm_saved", "cm_safe", "meta_saved"):
        data[key + "_error_s"] = data[key + "_s"] - gain
    data["correct"] = (gain > 0) == (not auto)
    data["typical_direction_correct"] = (gain > 0) == (score["cm_saved_s"] > 0)
    data["meta_direction_correct"] = (gain > 0) == score["meta_grant"]
    data["correct_including_gate"] = (observed > 0) == (not auto)
    data["regret_s"] = 0 if data["correct"] else abs(gain)
    data["effective_move_pause_s"] = data["move_s"] - 512 * n / data["move_steady_tps"]
    # Largest pause consistent with an earlier completion using the controller's
    # unchanged rate assumptions. This diagnostic does not feed into dispatch.
    data["meta_affordable_pause_s"] = data["meta_saved_s"] + data["meta_pause_s"]
    data["cm_affordable_pause_s"] = data["cm_saved_s"] + data["cm_pause_s"]
    data["online_move_rate_error_pct"] = 100 * (
        data["cm_after_tps"] / data["move_steady_tps"] - 1
    )
    data["saved_pct"] = 100 * gain / data["stay_s"]
    # Attribute signed gain error. A warm throughput estimate alone cannot
    # explain a jump between measured restart times on the same three hosts.
    for key in ("cm", "meta"):
        stay_error = data[key + "_stay_s"] - data["stay_s"]
        pause_error = data[key + "_pause_s"] - data["effective_move_pause_s"]
        compute_error = (
            data[key + "_move_s"]
            - data[key + "_pause_s"]
            - 512 * n / data["move_steady_tps"]
        )
        assert isclose(
            stay_error - pause_error - compute_error,
            data[key + "_saved_error_s"],
            abs_tol=1e-8,
        )
        data[key + "_error_components_s"] = dict(
            stay=stay_error, pause=pause_error, steady_work=compute_error
        )
    return data


def verify_kit(folder, plan):
    sources = folder / "sources"
    expected = (sources / "inputs.sha256").read_text()
    with tarfile.open(sources / "kit.tgz") as kit:
        assert kit.extractfile("inputs.sha256").read().decode() == expected
        for line in expected.splitlines():
            h, f = line.split("  ", 1)
            assert hashlib.sha256(kit.extractfile(f).read()).hexdigest() == h
        history = json.load(kit.extractfile("prior.json"))
        ctrl = hashlib.sha256(kit.extractfile("control.tgz").read()).hexdigest()
    fingerprints = set()
    for pair in plan["pairs"]:
        for role in ("stay", "move"):
            root = folder / pair[role]
            base = root / "result/node-0"
            assert load(base / "auto1/sealed.json")["profile"]["history"] == history
            assert [ctrl, "control.tgz"] in [
                line.split()
                for line in (base / "slurm/inputs.sha256").read_text().splitlines()
            ]
            fingerprints.add(
                tuple(
                    (base / name).read_text()
                    for name in ("build.sha256", "plugin.sha256")
                )
            )
            text = (root / "control.log").read_text()
            assert text.count("No KFD PIDs currently running!") == 6
            assert (
                text.count("ACTIVE 400 Gb/sec") == 12 and "PARENT_STILL_RUNNING" in text
            )
    assert len(fingerprints) == 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="Contains manifest.json and run directories"
    )
    parser.add_argument(
        "--output", type=Path, help="Save the full audit and the compact CSV"
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    plan = load(args.folder / "manifest.json")
    verify_kit(args.folder, plan)
    pairs = []
    for pair in plan["pairs"]:
        n = pair["steps"]
        row = result(args.folder / pair["stay"], args.folder / pair["move"], n)
        pairs.append(row)
        print(
            n,
            row["action"],
            "branch",
            round(row["saved_s"], 3),
            "gate",
            round(row["saved_from_update89_s"], 3),
            "estimates",
            round(row["cm_saved_s"], 3),
            round(row["meta_saved_s"], 3),
            "matched",
            row["checkpoint_matches"],
            row["final_matches"],
        )
    assert len(set(x for r in pairs for x in r["attempts"].values())) == 2 * len(pairs)
    assert all(
        r["hosts"] == pairs[0]["hosts"] and r["layout"] == pairs[0]["layout"]
        for r in pairs
    )
    names = "remaining_after_decision remaining_after_fault action cm_verdict cm_pause_s branch_to_common_s cm_stay_s cm_move_s meta_stay_s meta_move_s stay_s move_s saved_s cm_raw_saved_s cm_saved_s cm_safe_s meta_saved_s meta_mode cm_saved_error_s meta_saved_error_s saved_from_update89_s saved_from_update40_s correct correct_including_gate regret_s checkpoint_matches final_matches saved_pct cm_affordable_pause_s meta_affordable_pause_s effective_move_pause_s online_move_rate_error_pct".split()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "results.json").write_text(
            json.dumps(pairs, indent=2, allow_nan=False) + "\n"
        )

        # Descriptive statistics of a fixed matched set, not an estimate of a
        # production failure distribution or an independent classifier test.
        def avg(field):
            return sum(abs(r[field]) for r in pairs) / len(pairs)

        summary = dict(
            pairs=len(pairs),
            actions_matching_faster_branch=sum(r["correct"] for r in pairs),
            matching_with_checkpoint_and_wait=sum(
                r["correct_including_gate"] for r in pairs
            ),
            typical_mae_s=avg("cm_saved_error_s"),
            safe_mae_s=avg("cm_safe_error_s"),
            scheduler_mae_s=avg("meta_saved_error_s"),
            native_grants=sum(
                r["meta_mode"] == "allocation" and r["meta_grant"] for r in pairs
            ),
            diagnostic_submissions=sum(r["meta_mode"] == "diagnostic" for r in pairs),
            max_abs_rate_error_pct=max(
                abs(r["online_move_rate_error_pct"]) for r in pairs
            ),
            overall_regret_s=sum(r["regret_s"] for r in pairs),
        )
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        with (args.output / "pairs.csv").open("w", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=names, extrasaction="ignore")
            w.writeheader()
            w.writerows(pairs)


if __name__ == "__main__":
    main()
