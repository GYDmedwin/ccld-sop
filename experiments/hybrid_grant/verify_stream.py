"""Offline validation of live, nonblocking hybrid training and capacity decisions.

Only clocks on the retained host are compared. Remote progress is checked through
the matched DP collectives, the step receipts and the per-step group broadcast.
"""

import argparse
from dataclasses import asdict
import json
from math import isclose
from pathlib import Path
import sys
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ccld_sop.benefit import Rates, Forecast, compare
from ccld_sop.opportunity import Work
from experiments.hybrid_grant import audit, paired
from experiments.one_side.verify import (
    devices,
    hashes,
    injection,
    lines,
    load,
    one,
    proof,
    rate,
    updates,
)


def _interval(local, start, end):
    """Count complete update receipts on all eight local ranks.

    Bound all-rank progress conservatively. Before update i, the remote DP
    copy must receive the i-1 control broadcast. Its gradient for i+1 must
    arrive before the local i+1 optimizer completes. Exclude both endpoints.
    """
    assert start <= end
    inside = [
        step for step in local[0] if all(start < r[step]["mono"] < end for r in local)
    ]

    # A rank may have finished i before the ask and its peers after it.
    # That advances the common step even when i is not fully inside the window.
    def common(edge):
        return max(
            (s for s in local[0] if all(r[s]["mono"] < edge for r in local)),
            default=0,
        )

    before, after = common(start), common(end)
    return dict(
        seconds=(end - start) / 1e9,
        retained_common_before=before,
        retained_common_after=after,
        retained_common_advanced=after - before,
        retained_updates=len(inside),
        first=inside[0] if inside else None,
        last=inside[-1] if inside else None,
        all_rank_updates_at_least=max(0, len(inside) - 2),
    )


def _training(path, epoch, begin, end, lib, hosts):
    meta = load(path / "manifest.json")
    assert meta["job"] == "mixed" and meta["epoch"] == epoch
    assert meta["resume_step"] == (begin - 1 if epoch else None)
    assert devices(path) == tuple(hosts)
    start, exited = audit.identities(path)
    workers = proof(path, not epoch)
    paired._relay(path, workers, resumed=bool(epoch))
    groups, _ = audit.paired(path, workers, begin, end)
    for r, w in workers.items():
        assert one(w, "layout")["lib"] == lib
        assert all(v["worker_pid"] == start[r]["pid"] and v["rank"] == r for v in w)
        assert (
            start[r]["observed_ns"]
            < w[0]["ns"]
            < w[-1]["ns"]
            < exited[r]["observed_ns"]
        )
        assert all(a["mono"] < b["mono"] for a, b in zip(w, w[1:]))
        assert one(w, "finish")["samples"] == 4 * end
        assert hashes(w, "finish") == hashes(workers[r ^ 8], "finish")
    return workers, groups, start, exited


def _saves(workers, stop, every):
    expected = list(range(89, stop + 1, every)) if every else [89]
    saved = {}
    for r, w in workers.items():
        step = updates(w)
        edge = one(w, "boundary")
        assert step[40]["mono"] < edge["mono"] < step[41]["begin"]
        assert edge["qp_errors"] == (2 if r in (8, 12) else 0)
        rows = [x for x in w if x["event"] == "saved"]
        assert [x["step"] for x in rows] == expected
        for s, x in zip(expected, rows, strict=True):
            assert step[s]["mono"] < x["mono"]
            if s < stop:
                assert x["mono"] < step[s + 1]["begin"]
            if r >= 8:
                assert (x["model"], x["adamw"]) == (
                    saved[s][r - 8]["model"],
                    saved[s][r - 8]["adamw"],
                )
            saved.setdefault(s, {})[r] = x
    return saved


def _observed(health, workers, groups):
    assert (
        health["transport"] == "frames_repaired" and health["performance"] == "observed"
    )
    assert health["dp_groups"] == 8 and health["affected_dp"] == [[0, 8], [4, 12]]
    assert len(health["repairs"]) == 4
    assert {x["fault_rank"] for x in health["repairs"]} == {8, 12}
    assert all(
        x["method"] == "drained_boundary" and x["step"] == 41 and x["primary"] == 0
        for x in health["repairs"]
    )
    for w in [health["reference"], *health["windows"]]:
        lo, hi = w["first"], w["last"]
        assert hi <= health["common"]
        assert isclose(w["step_ms"], 512000 / rate(workers, lo - 1, hi))
        for pair, times in groups.items():
            assert isclose(
                median(times[i] for i in range(lo, hi + 1)), w["dp_ms"][pair]
            )


def _prices(rows, workers, saved, total, events):
    """Recompute the quote/decision with actual training windows and checkpoint."""
    records = []
    last = 0
    local = [updates(workers[i]) for i in range(8)]
    cache = {}
    baseline = rate(workers, 16, 40)
    for d in rows:
        step = d["common"]
        if not step:
            continue
        assert last <= step and all(w[step]["mono"] <= d["mono"] for w in local)
        last = step
        b = d.get("benefit") or {}
        known = [e["step"] for e in events if e["mono"] < d["mono"]]
        assert d["checkpoint"] == max(known, default=None)
        if "from_step" not in b:
            continue
        ckpt = b["from_step"]
        assert ckpt == d["checkpoint"] and ckpt in saved and ckpt <= step
        assert all(saved[ckpt][r]["mono"] < d["mono"] for r in range(8))
        assert b["tokens_per_update"] == 512
        assert b["redo_now_tokens"] == (step - ckpt) * 512
        assert b["remaining_tokens"] == (total - step) * 512
        lo, hi = b["window"]
        assert lo < hi <= step
        if (lo, hi) not in cache:
            # The price uses two equal, complete measurement windows. The
            # downside scenario uses whichever interval retained the most work.
            mid = (lo + hi) // 2
            current = rate(workers, lo - 1, hi)
            fast = max(current, rate(workers, lo - 1, mid), rate(workers, mid, hi))
            cache[lo, hi] = dict(before=baseline, current=current, fast_window=fast)
        assert all(isclose(b["rates"][k], v) for k, v in cache[lo, hi].items())
        result = compare(
            Rates(**b["rates"]),
            b["remaining_tokens"],
            b["ready_in_s"],
            b["pause_s"],
            b["redo_now_tokens"],
            Forecast(**b["forecast"]),
            slow_pause_s=b["handover"]["slow"],
        )
        assert all(b[k] == v for k, v in asdict(result).items())
        if b["verdict"] in ("replace", "optional_gain"):
            assert result.worthwhile
        if b["verdict"] in ("too_late", "no_robust_gain"):
            assert not result.worthwhile
        records.append(
            dict(
                step=step,
                checkpoint=ckpt,
                replay=step - ckpt,
                remaining=total - step,
                net_s=result.conservative_saved_s,
                verdict=b["verdict"],
                request=d["request"],
                work=Work.from_estimate(step, b),
                mono=d["mono"],
            )
        )
    return records


def _ready(chain, rpc, host, device, after):
    inspection = next(
        e
        for e in chain
        if e["event"] == "inspection" and e["node"] == host and e["mono"] > after
    )
    ticket = inspection["round"]
    (checked,) = [
        e
        for e in rpc
        if e["op"] == "check" and e["args"] == [device] and e["result"] == ticket
    ]
    (passed,) = [
        e for e in rpc if e["op"] == "result" and e["args"] == [device, ticket, True]
    ]
    (done,) = [
        e
        for e in chain
        if e["event"] == "ready" and e["node"] == host and e["round"] == ticket
    ]
    assert (
        after
        < checked["start"]
        <= checked["end"]
        < inspection["mono"]
        < passed["start"]
        < done["mono"]
    )
    assert done["reply"] == passed["result"] == "SOP2/READY/0"
    audit.check_idle(done["reading"])
    return (done["mono"] - after) / 1e9


def _restart(root, old, workers, exited, saved, report, lib, chain, rpc, cap):
    request = report["request"]
    checkpoint = report["loaded"]
    new = root / "resume1"
    hosts = report["restored"]
    total = report["final"]
    first = checkpoint + 1
    assert load(new / "manifest.json")["attempt"] == report["attempt"]
    assert load(new / "domain.json") == load(old / "domain.json")
    after, _, active, _ = _training(new, 1, first, total, lib, hosts)
    old_instances = {x["instance"] for x in exited.values()}
    assert not old_instances & {x["instance"] for x in active.values()}
    snap = load(new / "restart-evidence.json")
    assert (
        snap["request"] == request
        and snap["epoch"] == 1
        and snap["attempt"] == report["attempt"]
    )
    assert (
        snap["first"] == first
        and snap["checkpoint"] == checkpoint
        and len(snap["ranks"]) == 16
    )
    for r, w in after.items():
        branch = one(workers[r], "branch")
        assert branch["action"] == "stop" and branch["step"] == report["old_last"]
        assert branch["request"] == request and branch["checkpoint"] == checkpoint
        assert not any(x["event"] == "complete" for x in workers[r])
        loaded = one(w, "loaded")
        confirmed = one(w, "confirmed")
        assert one(w, "complete")["step"] == total
        assert loaded["step"] == checkpoint and confirmed["step"] == first
        assert loaded["request"] == confirmed["request"] == request
        assert (
            updates(w)[first]["mono"]
            < confirmed["mono"]
            < updates(w)[first + 1]["begin"]
        )
        row = snap["ranks"][r]
        assert row["rank"] == r and row["pid"] == loaded["worker_pid"]
        assert row["instance"] == active[r]["instance"]
        assert row["host"] == hosts[r // 8] and row["device"] == r % 8
        assert (
            hashes(w, "loaded")
            == tuple(saved[checkpoint][r][k] for k in ("model", "adamw"))
            == (row["model"], row["adamw"])
        )
        assert not any(
            x["event"] in {"boundary_switch", "qp_readback", "failed", "rx_cq_error"}
            for x in lines(new / f"transport-{r}.jsonl")
        )
    approved = one(cap, "approved")
    choice = one(chain, "cm_choice")
    assert choice["plan"]["mode"] == "managed" and choice["plan"]["request"] == request
    assert choice["benefit"] == approved["benefit"]
    assert load(old / "switch.json") == dict(
        attempt=report["attempt"], epoch=0, request=request, checkpoint=checkpoint
    )
    activate = one(cap, "activate")
    claim = load(old / f"handover-{request}.json")
    target = [h for h in hosts for _ in range(8)]
    assert (
        claim["action"] == "REPLACE"
        and claim["request"] == request
        and claim["from_step"] == checkpoint
    )
    assert (
        claim["attempt"] == report["attempt"]
        and claim["epoch"] == 0
        and claim["target"] == target
    )
    assert (
        approved["request"] == request
        and approved["benefit"]["from_step"] == checkpoint
        and approved["benefit"]["verdict"] == "replace"
        and checkpoint <= approved["common"] <= report["old_last"]
    )
    assert (
        activate["plan"]["request"] == request
        and activate["plan"]["checkpoint"] == checkpoint
    )
    assert activate["plan"]["hosts"] == target
    (start,) = [e for e in chain if e["event"] == "start" and e["epoch"] == 1]
    assert start["request"] == request and start["placement"] == list(hosts)
    assert start["checkpoint"] == checkpoint and start["authorized"] == [
        "v0001",
        "v0002",
        "v0003",
    ]
    assert set(one(chain, "fenced")["instances"]) == old_instances
    common = one(chain, "common")
    assert (
        common["step"] == first
        and common["loaded"] == checkpoint
        and common["request"] == request
    )
    proof_row = one(cap, "resumed")
    confirmed = proof_row["proof"]
    assert confirmed["digests_checked"] and confirmed["epoch"] == 1
    assert (
        confirmed["first"] == first
        and confirmed["loaded"] == checkpoint
        and confirmed["request"] == request
    )
    assert confirmed["instances"] == [x["instance"] for x in snap["ranks"]]
    (ack,) = [e for e in rpc if e["op"] == "acknowledge"]
    assert ack["args"][0]["request"] == request
    assert ack["args"][0]["rank_to_host"] == {
        str(i): "v0001" if i < 8 else "v0003" for i in range(16)
    }
    assert ack["result"] == one(cap, "verified")["reply"] == f"VERIFIED:{request}:v0003"
    branch = one(workers[0], "branch")["mono"]
    assert (
        approved["mono"]
        < activate["mono"]
        < choice["mono"]
        < branch
        < max(exited[i]["observed_mono_ns"] for i in range(8))
        < one(chain, "fenced")["mono"]
        < start["mono"]
        < min(active[i]["observed_mono_ns"] for i in range(8))
    )
    assert (
        start["mono"]
        < one(after[0], "loaded")["mono"]
        < updates(after[0])[first]["mono"]
        < common["mono"]
        < proof_row["mono"]
        < ack["start"]
        < ack["end"]
        < one(cap, "verified")["mono"]
    )
    return dict(
        first=first,
        matching_digests=16,
        approval_common=approved["common"],
        priced_replay=approved["common"] - checkpoint,
        extra_replay=report["old_last"] - approved["common"],
        branch_to_common_s=(common["mono"] - branch) / 1e9,
        first_new_progress=report["old_last"] + 1,
        branch_to_net_progress_s=(
            updates(after[0])[report["old_last"] + 1]["mono"] - branch
        )
        / 1e9,
        new_steady_tps=rate(after, checkpoint + 16, total),
        complete=one(after[0], "complete")["mono"],
    )


def _quotes(root, cap, rpc, report, local):
    """Bind the controller session and measure progress during real quotes."""
    initial = load(root / "slurm/initial.json")
    active = initial["hosts"]
    assert active == ["v0001", "v0002"] and initial["spare"] == "v0003"
    assert all(x["run"] == initial["run"] and "error" not in x for x in rpc)
    assert len(set(x["ticket"] for x in rpc)) == len(rpc)
    assert all(a["end"] <= b["start"] for a, b in zip(rpc, rpc[1:]))
    assert all(a["mono"] < b["mono"] for a, b in zip(cap, cap[1:]))
    (binding,) = [x for x in rpc if x["op"] == "bind"]
    assert binding["result"] == [initial["job"], report["attempt"], 0]
    for x in rpc:
        if x["op"] in (
            "quote",
            "move",
            "status",
            "release",
            "cancel",
            "reconcile",
            "lookup_delivery",
        ):
            req = x["args"][0]
            assert (req["job_id"], req["attempt"], req["epoch"]) == (
                initial["job"],
                report["attempt"],
                0,
            )
            assert (
                req["retained"] == active and req["minimum"] == 0 and req["target"] == 1
            )
    quotes = [x for x in rpc if x["op"] == "quote"]
    assert quotes
    replies = {e["request"]["request_id"]: e for e in cap if e["event"] == "quote"}
    overlap = []
    for x in quotes:
        req = x["args"][0]
        assert req == x["result"]["request"]
        (ask,) = [
            e
            for e in cap
            if e["event"] == "ask" and e["request"]["request_id"] == req["request_id"]
        ]
        assert ask["mono"] < x["start"] and dict(ask["request"], retained=active) == req
        if req["request_id"] in replies:
            reply = replies[req["request_id"]]
            assert reply["request"] == ask["request"] and x["end"] < reply["mono"]
            assert reply["ready_in_s"] == x["result"]["ready_in_s"]
            interval = _interval(local, ask["mono"], reply["mono"])
            assert ask["common"] <= reply["common"] <= interval["retained_common_after"]
            interval.update(asked_common=ask["common"], reply_common=reply["common"])
            overlap.append(interval)
    assert len(overlap) == len(replies)
    report["first_quote"] = overlap[0] if overlap else None
    report["quotes_with_new_common_receipts"] = sum(
        x["reply_common"] > x["asked_common"] for x in overlap
    )
    report["quotes_with_local_progress"] = sum(
        x["retained_common_advanced"] > 0 for x in overlap
    )
    report["max_updates_while_quoting"] = max(
        (x["retained_common_advanced"] for x in overlap), default=0
    )
    return active


def _submitted(cap, rpc, report, addresses, prices, active):
    """Match every submission and revision to one independently verified price."""
    moves = [x for x in rpc if x["op"] == "move"]
    measurements = [e for e in cap if e["event"] in ("move", "refresh")]
    by_id = {}
    for x, e in zip(moves, measurements, strict=True):
        req, host, work, ms = x["args"]
        key = req["request_id"]
        assert dict(e["request"], retained=active) == req
        assert host == addresses[e["source"]] == "v0002" and ms > 0
        assert e["work"] == work and x["end"] < e["mono"]
        step = work["update"]
        cp = step - work["replay"]
        assert e["common"] == step and work["remaining"] == report["final"] - step
        candidates = [
            p
            for p in prices
            if p["step"] == step
            and p["checkpoint"] == cp
            and p["request"] == key
            and p["work"] == Work(**work)
            and p["verdict"] == "optional_gain"
        ]
        assert any(p["net_s"] == e["net_s"] for p in candidates)
        if key not in by_id:
            assert e["event"] == "move" and req["update"] == step
            by_id[key] = dict(request=key, submitted=x["end"], prices=[])
        else:
            assert e["event"] == "refresh"
        by_id[key]["prices"].append(
            dict(step=step, checkpoint=cp, replay=work["replay"], net_s=e["net_s"])
        )
    return by_id


def _requests(root, chain, cap, rpc, report, prices, local):
    """Follow each request separately, including price refreshes under one ID."""
    addresses = one(chain, "initial")["map"]
    original = list(report["hosts"])
    spare = report["spare"]
    active = _quotes(root, cap, rpc, report, local)
    by_id = _submitted(cap, rpc, report, addresses, prices, active)
    returns = 0
    for key, item in by_id.items():
        moves_for_key = [
            x for x in rpc if x["op"] == "move" and x["args"][0]["request_id"] == key
        ]
        req = moves_for_key[0]["args"][0]
        assert all(x["args"][0] == req for x in moves_for_key)

        def match(op):
            return [x for x in rpc if x["op"] == op and x["args"][0] == req]

        statuses = match("status")
        item["polls"] = len(statuses)
        evaluated = [p for p in prices if p["request"] == key]
        item["evaluations"] = len(evaluated)
        item["last_estimate"] = {
            k: v
            for k, v in evaluated[-1].items()
            if k not in ("work", "mono", "request")
        }
        # The first sign change need not be permanent. Preserve each crossing
        # and the first estimate using each new checkpoint, even in flight.
        item["estimate_changes"] = []
        item["first_nonpositive_step"] = None
        previous = None
        for price in evaluated:
            if price["net_s"] is None:
                continue
            signature = (price["checkpoint"], price["net_s"] > 0)
            if signature != previous:
                item["estimate_changes"].append(
                    {k: price[k] for k in ("step", "checkpoint", "replay", "net_s")}
                )
                previous = signature
            if price["net_s"] <= 0 and item["first_nonpositive_step"] is None:
                item["first_nonpositive_step"] = price["step"]
        submitted = item.pop("submitted")
        cancellations = match("cancel")
        releases = match("release")
        reads = [
            x
            for x in rpc
            if x["op"] == "readback"
            and (x.get("result") or {}).get("request") == key
            and x["result"]["status"] == "DELIVERED"
        ]
        if cancellations:
            (cancel,) = cancellations
            (notice,) = [
                e for e in cap if e["event"] == "cancel" and e["request"] == key
            ]
            assert cancel["end"] < notice["mono"]
            item.update(cancel_reason=notice["reason"], cancel_common=notice["common"])
        if not reads:
            assert cancellations and not releases and key != report.get("request")
            assert not (root / f"auto1/handover-{key}.json").exists()
            item["outcome"] = "cancel"
            item["while_pending"] = _interval(local, submitted, cancel["start"])
            terminal = cancel["start"]
        else:
            (read,) = reads
            receipt = read["result"]
            assert receipt["new_host"] == "v0003" and receipt[
                "allocation"
            ] == active + ["v0003"]
            assert receipt["gres"] == dict.fromkeys(receipt["allocation"], "gpu:8")
            assert receipt["node_states"] == dict.fromkeys(
                receipt["allocation"], "ALLOCATED"
            )
            assert any(
                x["result"] == "OFFER" and x["end"] < read["start"] for x in statuses
            )
            (delivered,) = [
                e
                for e in cap
                if e["event"] == "move_delivery" and e["receipt"]["request"] == key
            ]
            source = "delivered"
            proof = receipt
            if delivered.get("checked"):
                source = "delivery_checked"
                (lookup,) = [
                    x for x in match("lookup_delivery")
                    if x["result"] and read["end"] < x["start"] < x["end"] < delivered["mono"]
                ]
                proof = lookup["result"]
                # A read-only lookup has no donor transaction of its own.
                fields = ("status", "request", "new_host", "allocation")
                assert all(proof[k] == receipt[k] for k in fields)
            public = dict(proof, new_host=spare, allocation=original + [spare])
            assert delivered["receipt"] == public
            (received,) = [
                e for e in chain if e["event"] == source and e["receipt"] == public
            ]
            if delivered.get("checked"):
                assert lookup["end"] < received["mono"]
            assert read["end"] < received["mono"] < delivered["mono"]
            item["while_pending"] = _interval(local, submitted, read["start"])
            item["in_delivery"] = _interval(local, read["end"], received["mono"])
            (released,) = releases
            assert released["start"] > delivered["mono"]
            if key == report.get("request"):
                assert not cancellations
                item["outcome"] = "replace"
                (recheck,) = match("reconcile")
                assert recheck["args"][1] == receipt["allocation"]
                assert (
                    delivered["mono"]
                    < one(cap, "approved")["mono"]
                    < recheck["start"]
                    <= recheck["end"]
                    < one(cap, "activate")["mono"]
                )
                assert (
                    one(cap, "verified")["mono"]
                    < released["start"]
                    <= released["end"]
                    < one(cap, "release")["mono"]
                )
                assert one(cap, "release")["kept"] == released["result"]
                returned, kept = original[1], [original[0], spare]
                terminal = one(cap, "activate")["mono"]
            else:
                assert cancellations
                item["outcome"] = "return"
                returned, kept = spare, original
                (unused,) = [
                    e for e in cap if e["event"] == "abandon" and e["request"] == key
                ]
                assert (
                    unused["kept"] == released["result"]
                    and released["end"] < unused["mono"] < cancel["start"]
                )
                assert load(root / f"auto1/handover-{key}.json") == dict(
                    action="return", request=key
                )
                terminal = released["start"]
                item["from_receipt_to_return_s"] = (
                    released["end"] - received["mono"]
                ) / 1e9
                item["from_readback_to_return_s"] = (
                    released["end"] - read["end"]
                ) / 1e9
            item["after_delivery"] = _interval(local, read["end"], terminal)
            item["readmission_s"] = _ready(
                chain, rpc, returned, addresses[returned], released["end"]
            )
            item["returned_host"] = returned
            assert released["args"] == [
                req,
                addresses[returned],
                [addresses[h] for h in kept],
            ]
            assert (
                released["result"]["JobState"] == "RUNNING"
                and released["result"]["NumNodes"] == "2"
            )
            returns += 1
        item["until_decision"] = _interval(local, submitted, terminal)
        item["checkpoints_during_request"] = [
            e["step"]
            for e in chain
            if e["event"] == "checkpoint" and submitted < e["mono"] < terminal
        ]
    assert returns == len([x for x in rpc if x["op"] == "release"])
    assert returns == len([e for e in cap if e["event"] == "move_delivery"])
    assert set(by_id) == {
        e["request"] for e in cap if e["event"] in ("cancel", "approved")
    }
    return list(by_id.values())


def verify(directory):
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    folder = Path(directory)
    root = folder / "result/node-0"
    old, new = root / "auto1", root / "resume1"
    chain = lines(root / "chain.jsonl")
    exp = one(chain, "experiment")
    assert exp["arm"] == "stream" and exp["remaining"] == exp["policy_budget"]
    assert not any(
        e["event"] == "veto" or e["event"].startswith("comparison_") for e in chain
    )
    assert not (old / "hold.json").exists() and not (old / "gate").exists()
    manifest = load(old / "manifest.json")
    attempt = manifest["attempt"]
    total = 89 + exp["remaining"]
    hosts = devices(old)
    (spare,) = [h for h, v in one(chain, "initial")["map"].items() if v == "v0003"]
    _, builds = paired._outer(folder, attempt, (*hosts, spare))
    (lib,) = [v for k, v in builds.items() if "librccl.so" in k]
    log = (folder / "job.log").read_text()
    assert log.count(f'CONFIG {exp["remaining"]} stream') == 3
    assert log.count("INJECTION ") == 1 and f"INJECTION {hosts[1]} 0 4000" in log
    cap = lines(old / "capacity.jsonl")
    rpc = lines(root / "slurm/rpc.jsonl")
    decisions = lines(old / "decisions.jsonl")
    moved = new.exists()
    stop = one(lines(old / "worker-0.jsonl"), "branch")["step"] if moved else total
    workers, groups, _, exited = _training(old, 0, 1, stop, lib, hosts)
    assert 89 < stop <= total
    saved = _saves(workers, stop, exp["save_every"])
    observed = load(old / "observed.json")
    _observed(observed, workers, groups)
    assess = one(chain, "assess")
    assert (
        assess["source"] == hosts[1] and assess["affected"] == observed["affected_dp"]
    )
    assert assess["coverage"]["valid"] and assess["coverage"]["reported_ranks"] == 16
    assert observed["common"] >= 89
    injection(old, 0)
    local = [updates(workers[r]) for r in range(8)]
    events = [x for x in chain if x["event"] == "checkpoint"]
    assert events and [e["step"] for e in events] == list(saved)[: len(events)]
    for e in events:
        assert e["step"] <= e["common"]
        assert all(saved[e["step"]][i]["mono"] < e["mono"] for i in range(8))
    prices = _prices(decisions, workers, saved, total, events)
    report = dict(
        attempt=attempt,
        hosts=hosts,
        spare=spare,
        layout=dict(DP=2, TP=4, PP=2),
        final=total,
        old_last=stop,
        saved_steps=list(saved),
        reported_checkpoints=[e["step"] for e in events],
        replayed_updates=0,
        action="REPLACE" if moved else "CONTINUE",
        direct=observed["affected_dp"],
        first_observed=observed["common"],
        quotes=sum(e["op"] == "quote" for e in rpc),
        repricings=len(prices),
        healthy_tps=rate(workers, 16, 40),
        degraded_tps=rate(workers, 57, 89),
        experiment={
            k: exp[k] for k in ("remaining", "save_every", "ready_delay", "reply_delay")
        },
    )
    if moved:
        switch = one(workers[0], "branch")
        cp = switch["checkpoint"]
        assert cp in saved and cp <= stop < total
        report.update(
            request=switch["request"],
            restored=(hosts[0], spare),
            loaded=cp,
            replayed_updates=stop - cp,
        )
        report.update(
            _restart(root, old, workers, exited, saved, report, lib, chain, rpc, cap)
        )
        one(chain, "completed")
    else:
        assert not (old / "switch.json").exists()
        assert not any(
            e["event"] in {"activate", "resumed", "verified", "approved"} for e in cap
        )
        assert not any(e["op"] == "acknowledge" for e in rpc)
        assert not any(
            e["event"] in {"fenced", "common", "acknowledged"} for e in chain
        )
        for w in workers.values():
            assert not any(e["event"] in {"branch", "loaded", "confirmed"} for e in w)
            assert one(w, "complete")["step"] == total
        assert one(workers[0], "complete")["mono"] < one(chain, "continued")["mono"]
        report["complete"] = one(workers[0], "complete")["mono"]
    report["requests"] = _requests(root, chain, cap, rpc, report, prices, local)
    for request in report["requests"]:
        # An invalid observation can revoke a still-positive previous price.
        # The terminal policy decision is distinct from the last usable price.
        terminal = next(
            x for x in reversed(decisions) if x["request"] == request["request"]
        )
        if request["outcome"] == "replace":
            assert terminal["action"] == "REPLACE"
            assert terminal["common"] == report["approval_common"]
            assert terminal["benefit"] == one(cap, "approved")["benefit"]
        coverage = terminal["coverage"]
        request["terminal"] = dict(
            common=terminal["common"],
            checkpoint=terminal["checkpoint"],
            action=terminal["action"],
            reason=terminal["reason"],
            training=terminal["training"],
            coverage_valid=coverage["valid"],
            watermark_mismatch=coverage.get("watermark_mismatch", []),
            verdict=(terminal.get("benefit") or {}).get("verdict"),
        )
    report["outer"] = audit.verify_outer(
        folder, report, unused_spare=None if moved else spare
    )
    final = load(root / "slurm/final.json")
    assert final == one([dict(e, event=e["op"]) for e in rpc], "close")["result"]
    assert final["job"][1] == (["v0001", "v0003"] if moved else ["v0001", "v0002"])
    for node, state in final["nodes"].items():
        allocated = node in final["job"][1]
        assert state["State"] == ("ALLOCATED" if allocated else "IDLE")
        assert state["GresUsed"].split("(")[0] == ("gpu:8" if allocated else "gpu:0")
        if not allocated:
            assert state["Comment"] == "SOP2/READY/0"
    report["seconds_after_89"] = (report.pop("complete") - local[0][89]["mono"]) / 1e9
    report["effective_tps_after_89"] = (total - 89) * 512 / report["seconds_after_89"]
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    print(json.dumps(verify(p.parse_args().directory), indent=2, allow_nan=False))
