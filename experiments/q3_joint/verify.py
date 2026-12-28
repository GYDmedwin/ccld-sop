"""Cross-check the controller, CM, supervisor and actual training independently."""

from collections import defaultdict
from pathlib import Path
import argparse, json
from experiments.q32.verify import (
    ROOT,
    get,
    rows,
    only,
    find,
    slog,
    check_steps,
    check_first_update,
    compare_telemetry,
    verify_step,
    reference,
    calibration,
    optional,
    ordinary,
    target,
    seconds,
    check_inventory,
    check_receipt,
    incremental_steps,
)
from experiments.q33.verify import audited_group
from experiments.q35.verify import stream, WIDTH
from experiments.q3_joint.config import WAVES
from experiments.q3_joint.package import extend


def records(control, kind):
    return slog(control, "SOP_ASYNC " + kind + " ")


def grouped(control, kind, job):
    return [x for x in records(control, kind) if x["job"] == job]


def commits(d, binding, members, ref):
    """Handle holds and changes in group size, counting only full updates."""
    pre = binding["committed"]
    last = get(d / "committed.json")["step"] if members else pre
    steps = defaultdict(list)
    for path in d.glob("worker-*.jsonl"):
        for x in find(rows(path), "step"):
            assert x["pid"] == binding["pids"][str(x["rank"])]
            steps[x["step"]].append(x)
    assert sorted(steps) == list(range(1, last + 1))
    times = []
    for i in range(1, last + 1):
        ranks = [0, 1, 2] if i <= pre else members
        group = steps[i]
        assert sorted(x["rank"] for x in group) == ranks
        assert sorted(j for x in group for j in x["indices"]) == list(range(6))
        for x in group:
            assert x["size"] == len(ranks) and x["generation"] == int(i > pre)
            assert x["index"] == ranks.index(x["rank"])
            assert x["micro"] == binding["micro"] and x["micro"] * x[
                "accumulation"
            ] == len(x["indices"])
            verify_step(x, ref[i])
        if i > 3:
            times.append(max(x["commit_ns"] for x in group))
    assert (
        times == sorted(set(times)) and ref[pre]["state"] == binding["committed_state"]
    )
    return times


def recovery(d, control, events, ref):
    state = get(d / "state.json")
    reg = get(d / "registered.json")
    job = state["job"]
    pre = state["committed"]
    assert reg["active"] == state["hosts"] and reg["minimum"] == int(
        state["micro"] == 2
    )
    (alarm,) = [x for x in rows(d / "watch/watch.jsonl") if x["kind"] == "H1"]
    assert alarm["global_roots"] == [1] and alarm["parallel_domain"] == "DP"
    assert alarm["op_count"] == pre + 1 and alarm["comm_hash"] == state["comm_hash"]
    (fault,) = [x for x in find(events, "inject") if x["node"] == state["hosts"][1]]
    assert fault["pid"] == state["pids"]["1"] == get(d / "process_exit.json")["pid"]
    cap = rows(d / "capacity.jsonl")
    timeline = rows(d / "timeline.jsonl")
    request = cap[0]["request"]
    nonce = request["request_id"]
    assert request["attempt"] == state["attempt"] and request["job_id"] == job
    assert request["update"] == pre and request["retained"] == state["hosts"][::2]
    assert request["minimum"] == reg["minimum"] and fault["mono"] < cap[0]["mono"]
    replies = grouped(control, "decision", job)
    assert all(r["request"] == nonce for r in replies)
    statuses = [r["status"] for r in replies]
    grant = None
    info = dict(job=job, request=nonce)
    finish = target(events, "finished", d.name)
    assert finish["mono"] > cap[-1]["mono"]
    if reg["minimum"]:
        (req,) = grouped(control, "demand", job)
        assert req["request"] == nonce and len(find(cap, "submit")) == 1
        receipt = only(cap, "readback")["receipt"]
        assert receipt["request"] == nonce
        info["depth"] = int(req["depth"])
        if receipt["status"] == "DELIVERED":
            grant = receipt["new_host"]
            check_receipt(receipt, request, grant)
            assert statuses[:3] == ["QUEUED", "OFFER", "DELIVERED"]
            assert all(x["node"] == grant for x in replies[1:])
            info.update(node=grant, offer_wait_ms=int(replies[1]["elapsed_ms"]))
            (refill,) = grouped(control, "refill", job)
            assert refill["node"] == grant and refill["request"] == nonce
            assert any(
                t["node"] == grant
                and t["result"] == "PASS"
                and finish["mono"] < t["mono"] < (int(refill["ms"]) + 1) * 1_000_000
                for t in find(events, "test")
            )
        else:
            assert (
                statuses == ["QUEUED", "NO_CAPACITY"]
                and replies[-1]["reason"] == "deadline"
            )
            assert not grouped(control, "refill", job)
            (dropped,) = grouped(control, "unserved", job)
            assert dropped["request"] == nonce and dropped["node"] == "none"
    else:
        assert (
            not statuses
            and not grouped(control, "demand", job)
            and not find(cap, "submit")
        )
    if (d / "hold.json").exists():
        hold = get(d / "hold.json")
        assert (
            hold["first"] is None
            and hold["committed"] == pre
            and hold["request"] == nonce
        )
        assert (
            hold["native"]["JobId"] == job and hold["native"]["JobState"] == "RUNNING"
        )
        assert hold["native"]["NodeList"] == finish["receipt"]["NodeList"]
        assert hold["reason"] == only(cap, "escalated")["reason"]
        assert not find(cap, "verified") and not find(cap, "resumed")
        assert (
            not (d / "committed.json").exists()
            and not (d / "first_commit.json").exists()
        )
        held = only(timeline, "held")
        assert held["request"] == nonce and held["state"] == state["committed_state"]
        assert (
            not find(timeline, "authorize") and not (d / "worker-spare.jsonl").exists()
        )
        if grant:
            assert (
                statuses[-1] == "DELIVERED"
                and hold["reason"] == "unconfirmed_first_commit"
            )
            assert only(timeline, "launch_blocked")["request"] == nonce
            assert only(cap, "activate")["plan"]["request"] == nonce
            (back,) = grouped(control, "unverified_return", job)
            assert back["request"] == nonce and back["node"] == grant
        else:
            assert hold["reason"] == "capacity_exhausted" and not find(cap, "activate")
        times = commits(d, state, [], ref)
        return times, dict(
            info,
            path=hold["reason"],
            escalation_s=seconds(cap[-1]["mono"] - fault["mono"]),
        )
    plan = get(d / "plan.json")
    cm = get(d / "cm-plan.json")
    assert plan == only(cap, "activate")["plan"] and plan["request"] == nonce
    assert cm["action"] == plan["mode"].upper() and cm["from_step"] == pre
    assert cm["target"] == [plan["rank_to_host"][str(r)] for r in plan["members"]]
    check_inventory(d, cm["target"])
    proof = check_first_update(state, plan, get(d / "first_commit.json"))
    assert proof == only(cap, "resumed")["proof"] == only(cap, "verified")["first"]
    if grant:
        assert statuses == ["QUEUED", "OFFER", "DELIVERED", "VERIFIED"]
        assert (
            cap[-1]["reply"] == f"VERIFIED:{nonce}:{grant}" and grant == cm["target"][1]
        )
        times = check_steps(d, plan["members"], state, plan)
    else:
        assert plan["members"] == [0, 2] and cap[-1]["reply"] == "LOCAL"
        times = commits(d, state, plan["members"], ref)
    assert compare_telemetry(d, 0, [0, 1, 2], pre) == 3 * pre
    post = len(times) + 3 - pre
    assert compare_telemetry(d, 1, plan["members"], post) == len(plan["members"]) * post
    last, first = times[pre - 4 : pre - 2]
    assert (
        last
        < fault["mono"]
        < only(cap, "activate")["mono"]
        < first
        <= only(cap, "resumed")["mono"]
    )
    return times, dict(info, path=plan["mode"], post=post, gap_s=seconds(first - last))


def timeline(d, events, control, ids, begin):
    """Only monotonic timestamps. Keep Slurm delivery separate from CM readback."""
    log = []

    def add(ts, who, action, node=None):
        log.append(
            dict(ms=round((ts - begin) / 1e6, 1), job=who, event=action, node=node)
        )

    for e in events:
        if e["event"] in ("arrival", "ordinary_start", "finished", "interrupt"):
            add(e["mono"], e["key"], e["event"], e.get("receipt", {}).get("NodeList"))
        elif e["event"] in ("check", "test", "inject"):
            add(
                e["mono"],
                {"v0007": "c", "v0004": "h"}.get(e["node"], "pool"),
                e.get("result", e["event"]),
                e["node"],
            )
        elif e["event"] == "withdraw":
            add(e["mono"], "b", "withdraw")
    for k in ("b", "d"):
        path = d / k / "worker.jsonl"
        if path.exists():
            add(
                find(rows(path), "step")[0]["ns"],
                k,
                "first_step",
                target(events, "ordinary_start", k)["receipt"]["NodeList"],
            )
    for k in set(ids) & {"c", "h", "a"}:
        folder = d / k
        if (folder / "standby.jsonl").exists():
            for x in rows(folder / "standby.jsonl"):
                if x["event"] != "register":
                    add(x["mono"], k, x["event"], x["node"])
        for x in rows(folder / "capacity.jsonl"):
            if x["event"] in (
                "ask",
                "move",
                "resumed",
                "verified",
                "release",
                "survivors",
                "escalated",
            ):
                add(x["mono"], k, x["event"], x.get("node"))
        base = {x["request"]: int(x["ms"]) for x in grouped(control, "demand", ids[k])}
        for x in grouped(control, "price", ids[k]):
            base.setdefault(x["request"], int(x["ms"]))
        for x in grouped(control, "decision", ids[k]):
            t = base[x["request"]] + int(x["elapsed_ms"])
            add(
                t * 1_000_000,
                k,
                x["status"],
                x["node"] if x["node"] != "none" else None,
            )
    return sorted(log, key=lambda x: (x["ms"], x["job"]))


def priced_gain(control, log, decision, hist, ordinary_cap):
    # Compare the same price as Q3.2 even when consent excludes a move.
    at = int(decision["ms"])
    window = int(decision["window"])
    tail = control.split(f'SOP_ASYNC compare ms={at} node={decision["node"]}', 1)[0]
    last = records(tail, "price")[-1]
    work = {
        k: int(last[src])
        for k, src in zip(
            ("update", "remaining", "replay", "fast_us", "stay_us", "pause_ms"),
            ("step", "left", "redo", "fast_us", "stay_us", "pause"),
        )
    }
    assert any(
        x["work"] == work and x["request"]["request_id"] == last["request"]
        for x in log
        if x["event"] in ("move", "refresh")
    )
    gain = incremental_steps(window, at, int(last.get("basis_ms", last["ms"])), work)
    normal = min(
        ordinary_cap, max(0, window - hist["boot_ms"]) * 1000 // hist["ordinary_us"]
    )
    assert normal == int(decision["work"])
    return gain


def compare(control, log, decision, hist, ordinary_cap):
    gain = priced_gain(control, log, decision, hist, ordinary_cap)
    assert int(decision["gain"]) == (0 if decision["move"] == "0" else gain)
    return gain


def lifecycle(events, control, cfg, *, down=("v0004", "v0007"), demoted=()):
    initial, final = find(events, "snapshot")
    begin = only(events, "begin")["mono"]
    end = only(events, "done")["mono"]
    ids = {k: j["JobId"] for k, j in final["jobs"].items()}
    assert len(set(ids.values())) == len(ids)
    assert len(final["nodes"]) == 13
    for k, j in final["jobs"].items():
        if cfg.get("cancel") and k == "b":
            assert j["JobState"] == "CANCELLED"
            continue
        finish = target(events, "finished", k)["receipt"]
        assert j["JobState"] == "COMPLETED" and finish["JobState"] == "RUNNING"
        assert j["NodeList"] == finish["NodeList"] and j["Restarts"] == "0"
        if k in initial["jobs"]:
            assert j["StartTime"] == initial["jobs"][k]["StartTime"]
    for n, (status, gres, comment) in final["nodes"].items():
        assert status == ("DOWN" if n in down else "IDLE")
        assert gres == "gpu:0" and comment in (None, "SOP2/READY/0", "SOP2/NORMAL/0")
    # Every return has a native IDLE/zero GRES receipt and passes the recheck.
    changes = records(control, "state")
    returns = [x["node"] for x in changes if x["after"] == "SUSPECT"]
    checks = find(events, "check")
    assert sorted(returns) == sorted(x["node"] for x in checks)
    assert all(
        x["native"] == "IDLE" and x["gres"].split("(")[0] == "gpu:0" for x in checks
    )
    assert all(
        x["result"] == "PASS" and x["native"] == "IDLE" for x in find(events, "test")
    )
    assert set(demoted) <= set(returns)
    for n in set(returns):
        role = "NORMAL" if n in demoted else "READY"
        assert final["nodes"][n][-1] == f"SOP2/{role}/0"
        chain = [x for x in changes if x["node"] == n]
        for i, x in enumerate(chain):
            if x["after"] == "SUSPECT":
                assert [y["after"] for y in chain[i + 1 : i + 3]] == [
                    "CHECKING",
                    "READY",
                ]
                assert chain[i + 2]["reason"] == "PASS"
    return ids, begin, end, len(returns)


def wave(d, cfg, hist, ref):
    assert all(get(d / "provision.json")[k] == v for k, v in cfg.items())
    events = rows(d / "events.jsonl")
    control = (d / "controller.log").read_text()
    ids, begin, end, n_returns = lifecycle(events, control, cfg)
    result = dict(name=cfg["name"], ids=ids, begin=begin, end=end, returns=n_returns)
    info, counts = {}, {}
    for k in ("h", "c"):
        times, info[k] = recovery(d / k, control, events, ref)
        counts[k] = len(times)
    result["dp"] = info
    for k, (_, limit) in cfg["arrivals"].items():
        if cfg.get("cancel") and k == "b":
            assert not (d / k / "worker.jsonl").exists()
            continue
        assert target(events, "queued", k)["receipt"]["JobState"] == "PENDING"
        started = target(events, "ordinary_start", k)
        (grant,) = grouped(control, "lend", ids[k])
        assert grant["node"] == started["receipt"]["NodeList"]
        times = ordinary(d / k, ref)
        assert (
            started["mono"]
            < times[0]
            < times[-1]
            < target(events, "finished", k)["mono"]
        )
        assert len(times) == limit
        counts[k] = len(times)
    if cfg.get("private"):
        owner = rows(d / "c/standby.jsonl")
        consent = only(owner, "consent")
        version = only(owner, "register")["version"]
        assert consent["version"] == version and consent["peer"] == ids["b"]
        assert (
            consent["node"] == "v0009" and only(owner, "released")["peer"] == ids["b"]
        )
        assert any(
            x["owner"] == ids["c"]
            and x["version"] == version
            and x["peer"] == ids["b"]
            and x["action"] == "CONSENT"
            for x in records(control, "standby")
        )
        loans = [x for x in records(control, "loan") if x["owner"] == ids["c"]]
        assert all(x["version"] == version and x["node"] == "v0009" for x in loans)
        if cfg.get("cancel"):
            assert only(owner, "withdrawn")["peer"] == ids["b"]
            assert only(events, "withdraw")["job"] == ids["b"]
            assert not grouped(control, "lend", ids["b"])
            assert all(x["borrower"] in (ids["c"], ids["h"]) for x in loans)
            assert (
                target(events, "ordinary_start", "d")["receipt"]["NodeList"] != "v0009"
            )
        else:
            assert [x["borrower"] for x in loans] == [ids["b"]]
            f = next(x for x in find(events, "inject") if x["node"] == "v0007")
            start = target(events, "ordinary_start", "b")["mono"]
            steps = find(rows(d / "b/worker.jsonl"), "step")
            if cfg.get("after_first"):
                origin = only(events, "first_update")["commit"]
                assert origin == steps[0]["ns"]
                for key, delta in cfg["faults"].items():
                    assert (
                        origin + delta * 1_000_000
                        <= target(events, "interrupt", key)["mono"]
                    )
                assert start < origin < f["mono"] < steps[-1]["ns"]
            else:
                assert int(loans[0]["ms"]) * 1_000_000 < f["mono"] < start
            result["b_steps_before_fault"] = sum(x["ns"] < f["mono"] for x in steps)
            assert info["c"]["node"] == "v0010"
        (settled,) = [x for x in records(control, "settle") if x["owner"] == ids["c"]]
        assert (
            settled["version"] == version
            and settled["replacement"] == info["c"]["node"]
        )
    if cfg.get("tcp"):
        log, times, move = optional(d / "a", ref, hist)
        assert move["changed"] and move["updates_during_wait"] > 0
        check_inventory(d / "a", get(d / "a/cm-plan.json")["target"])
        asks = find(log, "ask")
        assert asks and find(log, "quote")
        cmp = records(control, "compare")
        dedicated = next(x for x in cmp if x["winner"] == ids["b"])
        assert dedicated["node"] == "v0009"
        assert move["first_queue_ns"] < (int(dedicated["ms"]) + 1) * 1_000_000
        assert dedicated["move"] == "0"
        gain = compare(control, log, dedicated, hist, cfg["arrivals"]["b"][1])
        result["excluded_move_steps"] = gain
        assert gain > int(dedicated["work"])
        (contest,) = [
            x for x in cmp if x["move"] == ids["a"] and x["ordinary"] == ids["d"]
        ]
        assert contest["winner"] == ids["a"] and int(contest["gain"]) > int(
            contest["work"]
        )
        compare(control, log, contest, hist, cfg["arrivals"]["d"][1])
        assert not grouped(control, "demand", ids["a"])
        counts["a"] = len(times)
        result["move"] = move
        result["comparisons"] = cmp
    result["steps"] = counts
    result["events"] = timeline(d, events, control, ids, begin)
    result["samples_s"] = round(sum(counts.values()) * 6e9 / (end - begin), 3)
    return result


def report(p, check, earlier=False):
    result = audited_group(p, ["live"], check, lambda kit, _: extend(kit), not check)
    ref = reference(0)
    hist = calibration(result / "calibrate", ref)
    d = result / "live"
    seq = [x.split() for x in (d / "sequence").read_text().splitlines()]
    assert [x[:3] for x in seq] == [
        ["WAVE", "live", f"w{i}"] for i in range(len(WAVES))
    ]
    assert len({x[-1] for x in seq}) == 1
    control = (d / "controller.log").read_text()
    assert records(control, "online") == [dict(width=str(WIDTH), fixed="0")]
    versions = stream(control, expected=7, unserved=1)
    waves = []
    for i, cfg in enumerate(WAVES):
        folder = d / f"w{i}"
        if earlier and cfg["name"] == "joint":
            cfg = dict(
                cfg,
                faults=dict(c=12800, h=14900),
                end=dict(c=24300, h=28200),
                arrivals=dict(b=[3900, 28], d=[11800, 14]),
            )
            del cfg["updates"], cfg["after_first"]
        assert (folder / "controller.log").read_text() in control
        x = wave(folder, cfg, hist, ref)
        if i:
            assert min(map(int, x["ids"].values())) > max(
                map(int, waves[-1]["ids"].values())
            )
        waves.append(x)
        print(x["name"], x["steps"], x["samples_s"])
    return dict(
        waves=waves,
        controller_pid=seq[0][-1],
        main_jobs=sum(len(x["ids"]) for x in waves),
        hard=len(records(control, "demand")),
        refills=len(records(control, "refill")),
        unserved=len(records(control, "unserved")),
        returns=sum(x["returns"] for x in waves),
        protected_targets=[x[2] for x in versions],
        effective_steps=sum(sum(x["steps"].values()) for x in waves),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-sources", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--earlier",
        action="store_true",
        help="Check the archived release-before-start run",
    )
    parser.add_argument(
        "--root", type=Path, default=ROOT.parent / "outputs/CCLD-Q3-Joint"
    )
    args = parser.parse_args()
    if args.earlier and args.check_sources:
        parser.error("the earlier timing uses its own archived inputs")
    folder = args.root / "release-before-start" if args.earlier else args.root
    data = report(folder, args.check_sources, args.earlier)
    path = ROOT / (
        "results/q3-joint-before.json" if args.earlier else "results/q3-joint.json"
    )
    if args.write:
        path.write_text(json.dumps(data, indent=2) + "\n")
    else:
        assert data == get(path)
    print("Verified", {k: v for k, v in data.items() if k != "waves"})
