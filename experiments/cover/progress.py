"""Offline retained updates in one private CPU training trial, independent of policy."""

from bisect import bisect_right
from pathlib import Path
from statistics import mean

from experiments.q32.verify import (
    check_first_update,
    check_receipt,
    find,
    get,
    only,
    ordinary,
    pair,
    reference,
    rows,
    slog,
    target,
    verify_step,
)

NS = 10**9
MS = 10**6
BATCH = 6
WARMUP = 3
CUTS = (30, 45, 60, 80)


def _optional(d, begin, updates, ref):
    """The final lineage contains the old prefix through the load point only."""
    init = get(d / "allocation.json")
    cap = rows(d / "capacity.jsonl")
    done = only(cap, "complete")
    old = pair(d, ref)
    assert done["step"] == updates == init["updates"]
    assert done["epoch"] in (0, 1)
    info = dict(job=init["job"], moved=bool(done["epoch"]), discarded=0, arrival_s=0.0)
    if not info["moved"]:
        assert len(old) == updates and not find(cap, "activate")
        assert not find(cap, "verified") and not (d / "next/allocation.json").exists()
        return list(old.values()), info

    act = only(cap, "activate")["plan"]
    cp, nonce = act["checkpoint"], act["request"]
    cm = get(d / "cm-plan.json")
    assert cm["action"] == "REPLACE" and cm["request"] == nonce
    assert cm["from_step"] == cp <= max(old) and act["hosts"] == cm["target"]
    assert act["job"] == init["job"] and act["attempt"] == init["attempt"]
    assert get(d / "next/allocation.json") == dict(act, updates=updates)
    (bid,) = [x for x in find(cap, "move") if x["request"]["request_id"] == nonce]
    (delivery,) = [
        x for x in find(cap, "move_delivery") if x["receipt"]["request"] == nonce
    ]
    node = delivery["receipt"]["new_host"]
    check_receipt(delivery["receipt"], bid["request"], node)
    assert act["hosts"] == [init["hosts"][0], node]
    new = pair(d / "next", ref)
    assert max(new) == updates
    resumed = only(cap, "resumed")
    assert len(resumed["proofs"]) == 2
    for rank, proof in enumerate(resumed["proofs"]):
        assert proof == get(d / f"next/proof-{rank}.json")
        assert proof["rank"] == rank and proof["host"] == act["hosts"][rank]
        assert proof["step"] == cp + 1 and proof["request"] == nonce
        assert proof["pid"] == get(d / f"next/ready-{rank}.json")
        assert proof["state"] == ref[cp + 1]["state"]
        assert proof["gradient"] == ref[cp + 1]["gradient"]
    ack, release = only(cap, "verified"), only(cap, "release")
    assert (
        ack["reply"] == f"VERIFIED:{nonce}:{node}" and release["node"] == bid["source"]
    )
    assert (
        delivery["mono"]
        < only(cap, "approved")["mono"]
        < only(cap, "retired")["mono"]
        < new[cp + 1]
        <= resumed["mono"]
        < ack["mono"]
        < release["mono"]
        < done["mono"]
    )
    info.update(
        node=node,
        checkpoint=cp,
        discarded=max(old) - cp,
        readback_s=(delivery["mono"] - begin) / NS,
        resume_s=(new[cp + 1] - begin) / NS,
        release_s=(release["mono"] - begin) / NS,
    )
    return [old[i] for i in range(1, cp + 1)] + list(new.values()), info


def _commits(d, state, plan, ref):
    """Validate every rank, including warmup. Charge each update at the last rank."""
    pre = state["committed"]
    done = get(d / "committed.json")
    assert done["request"] == plan["request"] and done["coverage_ok"]
    assert done["members"] == plan["members"] and done["epoch"] == plan["new_epoch"]
    assert (
        state["context"] == 0 and state["batch"] == BATCH and state["snapshot_verified"]
    )
    assert state["committed_state"] == plan["expected_state"] == ref[pre]["state"]
    assert WARMUP < pre < done["step"]
    commits = [[] for _ in range(done["step"] + 1)]
    for tag in ("0", "1", "2", "spare"):
        stream = rows(d / f"worker-{tag}.jsonl")
        rank = 1 if tag == "spare" else int(tag)
        pid = only(stream, "start")["pid"]
        if tag == "spare":
            assert (
                pid != state["pids"]["1"]
                and only(stream, "restored")["state"] == ref[pre]["state"]
            )
        else:
            assert pid == state["pids"][tag]
        if tag != "1":
            assert only(stream, "active")["host"] == plan["rank_to_host"][str(rank)]
        steps = find(stream, "step")
        first = pre + 1 if tag == "spare" else 1
        last = pre if tag == "1" else done["step"]
        assert [x["step"] for x in steps] == list(range(first, last + 1))
        for x in steps:
            k = x["step"]
            assert x["pid"] == pid and x["rank"] == x["index"] == rank
            assert x["generation"] == int(k > pre) and x["size"] == 3
            assert x["indices"] == list(range(rank, BATCH, 3))
            verify_step(x, ref[k])
            commits[k].append(x["commit_ns"])
    assert all(len(v) == 3 for v in commits[1:])
    return [max(v) for v in commits[WARMUP + 1 :]]


def _rigid(d, events, begin, cfg, ctrl, ref):
    k = d.name
    state, plan = get(d / "state.json"), get(d / "plan.json")
    cap = rows(d / "capacity.jsonl")
    sub, reply = only(cap, "submit"), only(cap, "readback")
    req = sub["request"]
    node, nonce = reply["receipt"]["new_host"], req["request_id"]
    assert req["job_id"] == state["job"] == plan["job"]
    assert req["attempt"] == state["attempt"] == plan["attempt"]
    assert req["minimum"] == req["target"] == 1 and req["update"] == state["committed"]
    assert plan["request"] == nonce and plan["members"] == [0, 1, 2]
    assert plan["mode"] == "replace" and plan["rank_to_host"]["1"] == node
    assert req["retained"] == state["hosts"][::2]
    assert plan["rank_to_host"] == {
        "0": state["hosts"][0],
        "1": node,
        "2": state["hosts"][2],
    }
    check_receipt(reply["receipt"], req, node)
    decisions = [
        r for r in slog(ctrl, "SOP_ASYNC decision ") if r["job"] == state["job"]
    ]
    assert [r["status"] for r in decisions] == [
        "QUEUED",
        "OFFER",
        "DELIVERED",
        "VERIFIED",
    ]
    assert all(r["request"] == nonce for r in decisions)
    assert all(r["node"] == node for r in decisions[1:])
    assert plan == only(cap, "activate")["plan"]
    proof = check_first_update(state, plan, get(d / "first_commit.json"))
    ack = only(cap, "verified")
    assert ack["reply"] == f"VERIFIED:{nonce}:{node}"
    assert proof == only(cap, "resumed")["proof"] == ack["first"]
    ticks = _commits(d, state, plan, ref)
    pos = state["committed"] - WARMUP
    last, resumed = ticks[pos - 1 : pos + 1]
    t = target(events, "interrupt", k)["mono"]
    (exited,) = [x for x in find(events, "inject") if x["node"] == state["hosts"][1]]
    assert exited["pid"] == state["pids"]["1"] == get(d / "process_exit.json")["pid"]
    assert begin + cfg["faults"][k] * MS <= t < exited["mono"] < sub["mono"]
    assert (
        last
        < exited["mono"]
        < sub["mono"]
        < reply["mono"]
        < only(cap, "activate")["mono"]
    )
    assert (
        only(cap, "activate")["mono"]
        < resumed
        <= only(cap, "resumed")["mono"]
        < ack["mono"]
    )
    arrival = target(events, "late", k)["mono"] if k == "z" else begin
    if k == "z":
        assert begin + cfg["late_ms"] * MS <= arrival < ticks[0]
    assert get(d / "window.json")["end_ns"] == begin + cfg["end"][k] * MS
    return ticks, dict(
        job=state["job"],
        node=node,
        request=nonce,
        arrival_s=(arrival - begin) / NS,
        interrupt_s=(t - begin) / NS,
        exit_s=(exited["mono"] - begin) / NS,
        request_s=(sub["mono"] - begin) / NS,
        readback_s=(reply["mono"] - begin) / NS,
        wait_s=(reply["mono"] - sub["mono"]) / NS,
        offer_wait_s=int(decisions[1]["elapsed_ms"]) / 1000,
        first_s=(resumed - begin) / NS,
        gap_s=(resumed - last) / NS,
        verified_s=(ack["mono"] - begin) / NS,
        after_updates=len(ticks) - pos,
    )


def _normal(d, events, begin, spec, ctrl, ref):
    k = d.name
    arrival = target(events, "arrival", k)["mono"]
    start = target(events, "ordinary_start", k)
    job = get(d / "demand.json")["job"]
    (grant,) = [g for g in slog(ctrl, "SOP_ASYNC lend ") if g["job"] == job]
    assert (
        start["receipt"]["JobId"] == job and start["receipt"]["JobState"] == "RUNNING"
    )
    assert grant["node"] == start["receipt"]["NodeList"]
    ticks = ordinary(d, ref)
    assert len(ticks) == spec[1] and begin + spec[0] * MS <= arrival
    assert arrival // MS <= int(grant["ms"]) <= start["mono"] // MS
    assert arrival <= target(events, "queued", k)["mono"] < start["mono"] < ticks[0]
    return ticks, dict(
        job=job,
        node=grant["node"],
        arrival_s=(arrival - begin) / NS,
        admitted_s=(int(grant["ms"]) * MS - begin) / NS,
        native_s=(start["mono"] - begin) / NS,
        first_s=(ticks[0] - begin) / NS,
        wait_s=(ticks[0] - arrival) / NS,
    )


def _waits(items):
    values = [v["wait_s"] for v in items.values()]
    return dict(mean=mean(values), max=max(values), sum=sum(values))


def measure(root):
    """Count final-lineage updates in (0, t]. Times use the shared window start.

    start_s is the first useful update. For restarted jobs first_s is the first
    update after the interruption. Request wait ends at CM readback. Ordinary
    job wait includes native scheduling and startup through the first update.
    """
    root = Path(root)
    cfg = get(root / "provision.json")
    events = rows(root / "events.jsonl")
    begin = get(root / "window.json")["start_ns"]
    end = only(events, "done")["mono"]
    ctrl = (root / "controller.log").read_text()
    longest = max(
        cfg["updates"],
        *(v[1] for v in cfg["arrivals"].values()),
        *(get(root / k / "committed.json")["step"] for k in cfg["faults"]),
    )
    ref = reference(0, steps=1024 * ((longest + 1023) // 1024))
    clocks, rigid, normal = {}, {}, {}
    clocks["a"], a = _optional(root / "a", begin, cfg["updates"], ref)
    for k in cfg["faults"]:
        clocks[k], rigid[k] = _rigid(root / k, events, begin, cfg, ctrl, ref)
    for k, spec in cfg["arrivals"].items():
        clocks[k], normal[k] = _normal(root / k, events, begin, spec, ctrl, ref)
    jobs = {"a": a, **rigid, **normal}
    (final,) = [x for x in find(events, "snapshot") if x["phase"] == "final"]
    assert final["jobs"].keys() == jobs.keys()
    assert len({r["job"] for r in jobs.values()}) == len(jobs)
    for k, v in clocks.items():
        finish = target(events, "finished", k)
        assert finish["job"] == jobs[k]["job"] == final["jobs"][k]["JobId"]
        assert final["jobs"][k]["JobState"] == "COMPLETED"
        assert v == sorted(set(v)) and begin < v[0] <= v[-1] < finish["mono"]
        assert finish["mono"] < target(events, "complete_ack", k)["mono"] < end
        jobs[k].update(
            steps=len(v),
            samples=BATCH * len(v),
            start_s=(v[0] - begin) / NS,
            startup_wait_s=(v[0] - begin) / NS - jobs[k]["arrival_s"],
            finish_s=(v[-1] - begin) / NS,
            retained={t: bisect_right(v, begin + t * NS) for t in CUTS},
        )
    last = max(v[-1] for v in clocks.values())
    samples = BATCH * sum(map(len, clocks.values()))
    return dict(
        sps={t: BATCH * sum(v["retained"][t] for v in jobs.values()) / t for t in CUTS},
        finish_sps=samples * NS / (last - begin),
        drain_sps=samples * NS / (end - begin),
        samples=samples,
        last_update_s=(last - begin) / NS,
        drained_s=(end - begin) / NS,
        total_steps={k: len(v) for k, v in clocks.items()},
        per_job=jobs,
        rigid=rigid,
        normal=normal,
        a_move=a["moved"],
        a_finish_s=a["finish_s"],
        normal_wait_s=_waits(normal),
        rigid_wait_s=_waits(rigid),
    )
