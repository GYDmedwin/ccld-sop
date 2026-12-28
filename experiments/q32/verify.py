"""Reconstruct placements and useful updates from Slurm, CM and worker evidence."""

import argparse
import json
import sys
from pathlib import Path

from tools.prepare_metastack import ROOT

sys.path[:0] = [str(ROOT / ".build"), str(ROOT.parent / "outputs/CCLD-Reserve/tests")]
from verify import get, rows, find, only, slog, check_steps, compare_telemetry
from reference import reference
from cluster_manager.runtime.recovery_policy import check_first_update


def pair(d, ref):
    runs = []
    init = get(d / "allocation.json")
    for r in (0, 1):
        stream = rows(d / f"worker-{r}.jsonl")
        start = init.get("checkpoint", 0)
        pid = get(d / f"ready-{r}.json")
        assert all(x["worker_pid"] == pid and x["rank"] == r for x in stream)
        assert only(stream, "layout")["host"] == init["hosts"][r]
        done = get(d / f"done-{r}.json")
        assert done["pid"] == pid
        updates = find(stream, "update")
        assert done["state"] == updates[-1]["state"]
        assert [x["step"] for x in updates] == list(range(start + 1, done["step"] + 1))
        for op, step in zip(rows(d / f"collective-{r}.jsonl"), updates, strict=True):
            assert (
                op["worker_pid"] == pid
                and op["seq"] == step["step"]
                and op["rank"] == r
            )
            assert op["lane"] == int(bool(init.get("delay_ms")) and step["step"] >= 41)
            assert op["comm"] == "tcp" and step["begin"] < op["start"] < step["mono"]
        if start:
            restored = only(stream, "restored")
            assert (
                restored["state"] == ref[start]["state"] and restored["step"] == start
            )
        for x in updates:
            verify_step(x, ref[x["step"]])
        runs.append(updates)
    assert len(runs[0]) == len(runs[1])
    for x, y in zip(*runs):
        assert sorted(x["indices"] + y["indices"]) == list(range(6))
        assert x["step"] == y["step"] and x["state"] == y["state"]
    return {x["step"]: max(x["mono"], y["mono"]) for x, y in zip(*runs)}


def verify_step(x, expected):
    assert x["gradient"] == expected["gradient"] and x["state"] == expected["state"]
    assert x["losses"] == [expected["losses"][i] for i in x["indices"]]


def ordinary(folder, ref):
    data = rows(folder / "worker.jsonl")
    log = find(data, "step")
    assert only(data, "start")["job"] == get(folder / "demand.json")["job"]
    assert len(set(x["pid"] for x in data)) == 1
    assert (
        len(log)
        == get(folder / "demand.json")["max_steps"]
        == only(data, "done")["steps"]
    )
    for i, x in enumerate(log, 1):
        assert x["step"] == i and x["indices"] == list(range(6))
        verify_step(x, ref[i])
    return [x["ns"] for x in log]


def calibration(folder, ref):
    hist = get(folder / "measured.json")
    pre = pair(folder / "a", ref)
    post = pair(folder / "a/next", ref)
    (sample,) = hist["profile"]["history"]
    assert len(pre) == len(post) == 40
    assert sample["pause_s"] == (post[41] - pre[40]) / 1e9
    assert sample["before_tps"] == 32 * 6 * 1e9 / (pre[40] - pre[8])
    assert sample["after_tps"] == 32 * 6 * 1e9 / (post[80] - post[48])
    ticks = ordinary(folder / "b", ref)
    assert hist["ordinary_us"] == round((ticks[-1] - ticks[1]) / 24e3)
    mark = only(rows(folder / "events.jsonl"), "launch")["mono_start"]
    boot = only(rows(folder / "b/worker.jsonl"), "ready")["ns"] - mark
    assert hist["boot_ms"] == round(boot / 1e6)
    return hist


def rigid(c):
    state = get(c / "state.json")
    pre = state["committed"]
    (alarm,) = [v for v in rows(c / "watch/watch.jsonl") if v["kind"] == "H1"]
    assert alarm["global_roots"] == [1] and alarm["op_count"] == pre + 1
    assert alarm["parallel_domain"] == "DP" and alarm["comm_hash"] == state["comm_hash"]
    plan = get(c / "plan.json")
    log = rows(c / "capacity.jsonl")
    assert [x["event"] for x in log] == [
        "submit",
        "readback",
        "activate",
        "resumed",
        "verified",
    ]
    request = only(log, "submit")["request"]
    assert request["minimum"] == request["target"] == 1 and request["update"] == pre
    assert plan["mode"] == "replace" and plan["request"] == request["request_id"]
    host = plan["rank_to_host"]["1"]
    assert plan["failed"] == 1 and plan["members"] == [0, 1, 2]
    assert plan["rank_to_host"] == {"0": "v0003", "1": host, "2": "v0005"}
    check_receipt(only(log, "readback")["receipt"], request, host)
    assert (
        check_first_update(state, plan, get(c / "first_commit.json"))
        == only(log, "resumed")["proof"]
    )
    clocks = check_steps(c, plan["members"], state, plan)
    assert (
        clocks[pre - 4]
        < log[0]["mono"]
        < log[1]["mono"]
        < clocks[pre - 3]
        <= log[3]["mono"]
    )
    assert compare_telemetry(c, 0, [0, 1, 2], pre) == 3 * pre
    assert compare_telemetry(c, 1, plan["members"], len(clocks) + 3 - pre) == 3 * (
        len(clocks) + 3 - pre
    )
    return log, clocks, pre, host


def check_receipt(receipt, req, node):
    assert receipt["request"] == req["request_id"]
    assert receipt["status"] == "DELIVERED" and receipt["new_host"] == node
    assert receipt["allocation"] == sorted(req["retained"] + [node])
    assert receipt["job_receipt"]["JobId"] == req["job_id"]
    assert receipt["gres"] == {h: "gpu:8" for h in receipt["allocation"]}
    assert receipt["node_states"] == {h: "ALLOCATED" for h in receipt["allocation"]}


def optional(d, ref, hist):
    init = get(d / "allocation.json")
    assert init["profile"] == hist["profile"]
    pre = pair(d, ref)
    switch = only(rows(d / "transport-1.jsonl"), "reconnected")
    peer = only(rows(d / "transport-0.jsonl"), "peer_eof")
    assert (
        peer["digest"] == switch["digest"] == ref[41]["gradient"]
        and peer["seq"] == switch["seq"] == 41
    )
    assert switch["local_shutdown"] and switch["worker_pid"] == get(d / "ready-1.json")
    assert pre[switch["seq"] - 1] < switch["mono"] < pre[switch["seq"]]
    log = rows(d / "capacity.jsonl")
    done = only(log, "complete")
    assert done["step"] == init["updates"]
    bids = find(log, "move")
    assert bids and all(
        m["net_s"] > 0
        and m["source"] == init["hosts"][1]
        and m["request"]["minimum"] == 0
        for m in bids
    )
    first = bids[0]
    assert first["mono"] > switch["mono"] and find(log, "quote")
    end = only(log, "move_delivery")["mono"] if done["epoch"] else done["mono"]
    overlap = sum(first["mono"] < t < end for t in pre.values())
    if end - first["mono"] > 1_000_000_000:
        assert overlap > 0
    metrics = dict(
        first_gain_s=round(first["net_s"], 2),
        updates_during_wait=overlap,
        first_queue_ns=first["mono"],
    )
    if not done["epoch"]:
        assert max(pre) == done["step"] and not find(log, "activate")
        return log, list(pre.values()), dict(**metrics, changed=False)
    move = bids[-1]
    req = move["request"]
    delivered = only(log, "move_delivery")
    grant = delivered["receipt"]
    host = grant["new_host"]
    check_receipt(grant, req, host)
    approved = only(log, "approved")
    benefit = approved["benefit"]
    assert benefit["verdict"] == "replace" and benefit["conservative_saved_s"] > 0
    plan = get(d / "cm-plan.json")
    assert plan["action"] == "REPLACE" and plan["reason"] == "earlier_completion"
    activation = only(log, "activate")["plan"]
    assert activation["hosts"] == plan["target"] == [init["hosts"][0], host]
    cp = activation["checkpoint"]
    assert cp == benefit["from_step"] == plan["from_step"] <= max(pre)
    post = pair(d / "next", ref)
    assert max(post) == done["step"]
    assert get(d / "next/allocation.json") == dict(activation, updates=done["step"])
    proofs = only(log, "resumed")["proofs"]
    for r, p in enumerate(proofs):
        assert p == get(d / f"next/proof-{r}.json")
        assert p["rank"] == r and p["step"] == cp + 1 and p["host"] == plan["target"][r]
        assert p["pid"] == get(d / f"next/ready-{r}.json") != get(d / f"ready-{r}.json")
        assert all(
            p[k] == activation[k] for k in ("job", "attempt", "epoch", "request")
        )
        assert (
            p["state"] == ref[cp + 1]["state"]
            and p["gradient"] == ref[cp + 1]["gradient"]
        )
    ack = only(log, "verified")
    assert ack["reply"] == "VERIFIED:" + req["request_id"] + ":" + host
    release = only(log, "release")
    assert release["node"] == move["source"]
    assert (
        release["kept"]["JobId"] == init["job"] and release["kept"]["NumNodes"] == "2"
    )
    assert (
        move["mono"]
        < delivered["mono"]
        < approved["mono"]
        < only(log, "retired")["mono"]
        < post[cp + 1]
        <= only(log, "resumed")["mono"]
        < ack["mono"]
        < release["mono"]
        < done["mono"]
    )
    useful = [t for k, t in pre.items() if k <= cp] + list(post.values())
    assert len(useful) == done["step"] and useful == sorted(useful)
    return (
        log,
        useful,
        dict(
            **metrics,
            changed=True,
            host=host,
            replayed=max(pre) - cp,
            approved_gain_s=round(benefit["conservative_saved_s"], 2),
            pause_s=round((post[cp + 1] - pre[max(pre)]) / 1e9, 3),
            actual_remaining_s=round((useful[-1] - approved["mono"]) / 1e9, 2),
            stay_estimate_s=round(benefit["stay_s"], 2),
        ),
    )


def seconds(ns):
    return round(ns / 1e9, 3)


def target(records, kind, key):
    (item,) = [x for x in find(records, kind) if x["key"] == key]
    return item


def incremental_steps(window, at, last, p):
    """Reprice a proposed move without consulting the controller's gain."""
    elapsed = (at - last) * 1000 // p["stay_us"]
    remaining = max(0, p["remaining"] - elapsed)
    stay = min(remaining, window * 1000 // p["stay_us"])
    change = (
        max(0, window - p["pause_ms"]) * 1000 // p["fast_us"]
        - p["replay"]
        - elapsed
    )
    return max(0, min(remaining, change) - stay)


def controller(d, events, ids, bids, mandatory, normal, begin):
    """Recompute every logged comparison from CM prices & native job demands.
    Check the health/ownership transitions against independent worker evidence.
    """
    log = (d / "controller.log").read_text()
    initial, final = find(events, "snapshot")
    assert initial["phase"] == "initial" and final["phase"] == "final"
    assert len(initial["nodes"]) == len(final["nodes"]) == 13
    owners = {v: k for k, v in ids.items()}
    assert set(final["jobs"]) == set(ids)
    for k, j in final["jobs"].items():
        receipt = target(events, "finished", k)["receipt"]
        assert j["JobState"] == "COMPLETED" and j["JobId"] == ids[k] == receipt["JobId"]
        assert receipt["JobState"] == "RUNNING" and receipt["NodeList"] == j["NodeList"]
        assert receipt["StartTime"] == j["StartTime"] and j["Restarts"] == "0"
    assert final["nodes"]["v0004"][0] == "DOWN"
    assert final["nodes"]["v0007"] == ["IDLE", "gpu:0", "SOP2/QUARANTINED/0"]
    assert all(x[1] == "gpu:0" for x in final["nodes"].values())
    prices = {}
    states = {}
    queued = {}
    grants = []
    decisions = []
    lent = []
    returns = []
    need = only(mandatory, "submit")["request"]
    candidates = find(bids, "move") + find(bids, "refresh")
    for line in log.splitlines():
        if "SOP_ASYNC " not in line:
            continue
        cmd = line.split("SOP_ASYNC ")[1].split()[0]
        (x,) = slog(line, "SOP_ASYNC ")
        node = x.get("node")
        job = x.get("job")
        if cmd == "decision":
            if x["status"] == "QUEUED":
                assert job not in queued
                queued[job] = x["request"]
            elif x["status"] in ("NO_CAPACITY", "OFFER"):
                assert queued.pop(job) == x["request"]
                if x["status"] == "OFFER":
                    assert grants[-1] == [owners[job], node]
        if cmd == "price":
            assert job == ids["a"] and queued[job] == x["request"]
            work = dict(
                zip(
                    ("update", "remaining", "replay", "fast_us", "stay_us", "pause_ms"),
                    (
                        int(x[k])
                        for k in ("step", "left", "redo", "fast_us", "stay_us", "pause")
                    ),
                )
            )
            assert any(
                m["work"] == work and m["request"]["request_id"] == x["request"]
                for m in candidates
            )
            prices[job] = (int(x.get("basis_ms", x["ms"])), work)
        if cmd == "compare":
            assert ids["c"] not in queued
            assert (x["move"] == ids["a"]) == (ids["a"] in queued)
            assert x["window"] == "12000"
            assert (
                int(x["ready"])
                == list(states.values()).count("READY")
                > int(x["guard"])
            )
            window = int(x["window"])
            at = int(x["ms"])
            gain = work = 0
            if x["move"] != "0":
                assert x["move"] in queued
                last, p = prices[x["move"]]
                gain = incremental_steps(window, at, last, p)
            pending = [
                ids[k]
                for k in normal
                if k not in lent
                and target(events, "queued", k)["mono"] // 1_000_000 < at
            ]
            if pending:
                assert x["ordinary"] == min(pending, key=int)
            if x["ordinary"] != "0":
                k = owners[x["ordinary"]]
                us, boot, cap = normal[k]
                work = min(cap, max(0, window - boot) * 1000 // us)
                assert target(events, "arrival", k)["mono"] // 1000000 <= at
            assert (gain, work) == (int(x["gain"]), int(x["work"]))
            assert x["winner"] == (x["move"] if gain > work else x["ordinary"]) != "0"
            decisions.append(
                dict(
                    at_s=seconds(at * 1000000 - begin),
                    move=gain,
                    normal=work,
                    winner=owners[x["winner"]],
                    node=node,
                )
            )
        if cmd == "state":
            assert states.get(node, "NORMAL") == x["before"]
            states[node] = x["after"]
            if x["after"] in ("LEASED", "LENT"):
                name = owners[x["owner"]]
                assert x["before"] == "READY" and node != "v0007"
                assert (
                    name == "c"
                    if ids["c"] in queued
                    else [name, node]
                    == [decisions[-1]["winner"], decisions[-1]["node"]]
                )
                grants.append([name, node])
                if x["after"] == "LENT":
                    lent.append(name)
                    assert (
                        target(events, "ordinary_start", name)["receipt"]["NodeList"]
                        == node
                    )
            if x["after"] == "SUSPECT":
                assert x["before"] in ("IN_USE", "VERIFIED", "LENT")
                returns.append(node)
            if x["after"] == "READY":
                assert x["before"] == "CHECKING" and x["reason"] == "PASS"
            if x["after"] == "CHECKING":
                assert x["before"] in ("NORMAL", "QUARANTINED", "SUSPECT")
    assert not queued
    # A's displaced node must be enrolled before it can join the shared pool.
    if find(bids, "resumed"):
        old = only(bids, "release")
        assert any(
            x["node"] == old["node"]
            and x["reason"] == "return_pending"
            and x["owner"] == ids["a"]
            for x in slog(log, "SOP_ASYNC state ")
        )
        assert (
            min(x["mono"] for x in find(events, "check") if x["node"] == old["node"])
            > only(bids, "verified")["mono"]
        )
    for key in normal:
        started = target(events, "ordinary_start", key)
        finished = target(events, "finished", key)
        node = started["receipt"]["NodeList"]
        assert any(
            x["node"] == node and x["mono"] > finished["mono"]
            for x in find(events, "check")
        )
        assert not any(
            x["node"] == node and started["mono"] < x["mono"] < finished["mono"]
            for x in find(events, "check")
        )
    assert sorted(lent) == sorted(normal)
    assert sorted(k for k, n in grants) == sorted(
        set(ids) - ({"a"} if not find(bids, "resumed") else set())
    )
    changes = slog(log, "SOP_ASYNC decision ")
    hard = [x for x in changes if x["job"] == ids["c"]]
    assert [x["status"] for x in hard] == ["QUEUED", "OFFER", "DELIVERED", "VERIFIED"]
    assert all(x["request"] == need["request_id"] for x in hard)
    assert ["c", hard[2]["node"]] in grants
    assert hard[2]["node"] == only(mandatory, "readback")["receipt"]["new_host"]
    for node in set(returns):
        assert states[node] == "READY" and final["nodes"][node] == [
            "IDLE",
            "gpu:0",
            "SOP2/READY/0",
        ]
    checks = find(events, "check")
    tests = [x for x in find(events, "test") if x["node"] in set(returns)]
    assert all(x["native"] == "IDLE" and x["gres"].startswith("gpu:0") for x in checks)
    assert len(checks) == len(returns) + sum(x["result"] == "FAIL" for x in tests)
    assert len(returns) == len(grants) + int(bool(find(bids, "resumed")))
    for node in set(returns):
        done = [x for x in tests if x["node"] == node]
        assert len(done) >= returns.count(node)
        done = done[-sum(x["node"] == node for x in checks) :]
        starts = [x for x in checks if x["node"] == node]
        assert sum(x["result"] == "PASS" for x in done) == returns.count(node)
        assert all(
            x["native"] == "IDLE" and x["mono"] - y["mono"] >= 700_000_000
            for x, y in zip(done, starts)
        )
        evidence = [
            x["reason"]
            for x in slog(log, "SOP_ASYNC state ")
            if x["node"] == node and x["reason"] in ("PASS", "FAIL")
        ]
        assert evidence[-len(done) :] == [x["result"] for x in done]
        for i, x in enumerate(done):
            if x["result"] == "FAIL":
                assert starts[i + 1]["mono"] - x["mono"] >= 1_100_000_000
    ack = [x for x in changes if x["job"] == ids["a"] and x["status"] == "VERIFIED"]
    if find(bids, "resumed"):
        (ack,) = ack
        assert ack["node"] == only(bids, "move_delivery")["receipt"]["new_host"]
        assert ["a", ack["node"]] in grants
    merged = slog(log, "SOP_ASYNC merged ")
    assert len(merged) == 1 + int(bool(ack))
    for key, entry in [("a", x) for x in find(bids, "move_delivery")] + [
        ("c", only(mandatory, "readback"))
    ]:
        receipt = entry["receipt"]
        assert any(
            x["owner"] == ids[key]
            and x["node"] == receipt["new_host"]
            and x["donor"] == receipt["donor"]
            for x in merged
        )
    return dict(
        grants=grants,
        comparisons=decisions,
        returns=len(returns),
        rechecks=len(checks),
        failed_checks=len(checks) - len(returns),
        mandatory_delivery_ms=int(hard[2]["elapsed_ms"]),
    )


def check_inventory(d, target):
    view = get(d / "inventory.json")
    assert view["active"] == target and view["owned"] == sorted(target)
    assert not view["spare"]


def case(d, hist, ref, *, before=False):
    cfg = get(d / "provision.json")
    events = rows(d / "events.jsonl")
    begin = get(d / "window.json")["start_ns"]
    assert only(events, "interrupt")["mono"] < only(events, "inject")["mono"]
    bids, a, am = optional(d / "a", ref, hist)
    need, c, pre, host = rigid(d / "c")
    assert only(events, "inject")["mono"] < need[0]["mono"]
    am["first_ask_s"] = seconds(find(bids, "ask")[0]["mono"] - begin)
    am["request_s"] = seconds(am.pop("first_queue_ns") - begin)
    am["unknown_quotes"] = sum(x["ready_in_s"] is None for x in find(bids, "quote"))
    am["conditional_bids"] = len(find(bids, "conditional"))
    if am["changed"]:
        am["received_s"] = seconds(only(bids, "move_delivery")["mono"] - begin)
    if not before:
        check_inventory(d / "c", ["v0003", host, "v0005"])
        if am["changed"]:
            check_inventory(d / "a", only(bids, "activate")["plan"]["hosts"])
        for x in find(bids, "conditional"):
            assert any(
                q["ready_in_s"] is None and q["request"]["request_id"] == x["request"]
                for q in find(bids, "quote")
            )
        assert am["unknown_quotes"] == am["conditional_bids"]
    times = {"a": a, "c": c}
    ids = {k: get(d / k / "allocation.json")["job"] for k in times}
    normal = {}
    ordinary_wait = {}
    for k, (arrival, cap) in cfg["arrivals"].items():
        times[k] = ordinary(d / k, ref)
        ids[k] = get(d / k / "demand.json")["job"]
        req = target(events, "arrival", k)
        queued = target(events, "queued", k)["receipt"]
        run = target(events, "ordinary_start", k)
        normal[k] = [hist["ordinary_us"], hist["boot_ms"], cap]
        assert queued["Comment"] == "WORK5:" + ":".join(map(str, normal[k]))
        assert req["mono"] >= begin + arrival * 1e6
        assert (
            run["receipt"]["JobState"] == "RUNNING"
            and run["receipt"]["JobId"] == ids[k]
        )
        assert (
            req["mono"]
            < run["mono"]
            < times[k][0]
            <= times[k][-1]
            < target(events, "finished", k)["mono"]
        )
        ordinary_wait[k] = dict(
            arrival_s=seconds(req["mono"] - begin),
            wait_s=seconds(run["mono"] - req["mono"]),
            steps=len(times[k]),
        )
    result = controller(d, events, ids, bids, need, normal, begin)
    assert result["failed_checks"] == int(cfg["fail_once"])
    assert all(ts == sorted(set(ts)) and ts[0] > begin for ts in times.values())
    counts = {
        k: sum(t <= begin + 30_000_000_000 for t in ts) for k, ts in times.items()
    }
    return dict(
        scene=d.name,
        move=am,
        need=dict(
            submit_s=seconds(need[0]["mono"] - begin),
            node=host,
            first_update_s=seconds(c[pre - 3] - need[0]["mono"]),
            steps_after=len(c) + 3 - pre,
        ),
        normal=ordinary_wait,
        **result,
        valid_updates_30s=counts,
        samples_per_s_30s=sum(counts.values()) * 6 / 30,
        samples_per_s_by_window={
            h: round(
                sum(t <= begin + h * 1_000_000_000 for ts in times.values() for t in ts)
                * 6
                / h,
                3,
            )
            for h in (20, 25, 30, 35, 40, 45)
        },
        last_update_s={k: seconds(ts[-1] - begin) for k, ts in times.items()},
        total_effective_updates=sum(len(ts) for ts in times.values()),
    )


def report(folder):
    assert "PARENT_STILL_RUNNING" in (folder.parent / "control.log").read_text()
    assert "RESERVE_OK" in (folder.parent / "control.log").read_text()
    assert (
        (folder.parent / "accounting.txt").read_text().strip().startswith("COMPLETED|")
    )
    ref = reference(0)
    hist = calibration(folder / "calibrate", ref)
    cases = [
        case(folder / d, hist, ref) for d in ("move", "ordinary", "rigid", "early")
    ]
    previous = folder.parent / "before/result"
    assert get(folder / "early/provision.json") == get(
        previous / "early/provision.json"
    )
    earlier = case(
        previous / "early", calibration(previous / "calibrate", ref), ref, before=True
    )
    assert earlier["move"]["unknown_quotes"] and not earlier["move"]["conditional_bids"]
    assert cases[-1]["move"]["conditional_bids"]
    # Check experimental coverage without scripting specific grants at runtime.
    assert {case["grants"][0][0] for case in cases} == {"a", "b", "c"}
    comparisons = [
        p for trial in cases for p in trial["comparisons"] if p["move"] and p["normal"]
    ]
    assert {p["winner"] for p in comparisons} >= {"a", "b"}
    assert any(trial["failed_checks"] for trial in cases)
    assert any(trial["need"]["node"] == "v0002" for trial in cases)
    return (
        json.dumps(dict(measured=hist, cases=cases, before_early=earlier), indent=2)
        + "\n"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folder", nargs="?", type=Path, default=ROOT.parent / "outputs/CCLD-Q32/result"
    )
    p.add_argument("--write", action="store_true")
    p.add_argument("--check-sources", action="store_true")
    p.add_argument("--check-archive", action="store_true")
    args = p.parse_args()
    if args.check_sources or args.check_archive:
        from experiments.q31.verify import check_sources
        from experiments.q32.package import extend

        check_sources(args.folder.parent / "before/result", archive_only=True)
        check_sources(
            args.folder,
            archive_only=not args.check_sources,
            customize=lambda kit: extend(kit, ["move", "ordinary", "rigid", "early"]),
        )
    data = report(args.folder)
    target_file = ROOT / "results/q32.json"
    if args.write:
        target_file.write_text(data)
    assert target_file.read_text() == data
    print(data, end="")
