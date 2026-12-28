"""Recover continuous service from CM, Slurm, health and retained training evidence."""

import argparse
from collections import defaultdict, deque
import json
import tarfile

from experiments.e0 import verify as e0
from experiments.eta_live import verify as live
from experiments.eta_stream.config import FOLLOW, ORDERS, inputs
from experiments.eta_stream.package import extend
from experiments.q3_joint.verify import (
    find,
    get,
    grouped,
    records,
    rows,
    seconds,
    target,
)
from experiments.revision.verify import compare as prices

ARCHIVE = e0.ROOT.parent / "outputs/CCLD-ETA-Stream"
TARGET = e0.ROOT / "results/eta-stream.json"
MS = e0.MS
LATE = {"z": ("v0012", "v[0011,0013]")}
POOL = {"v0009", "v0010"}


def decisions(arm, ctrl, ids, hist, log, cfg, begin, arrivals, *, policy=None):
    """Replay the oldest eligible queued job, including any later A contests."""
    result = live.decisions(
        arm, ctrl, ids, hist, log, cfg, begin, arrivals, single=False, policy=policy
    )
    # The original stream has a single tier. The priority audit reconstructs
    # the eligible head from partition receipts and owner consent instead.
    pending = sorted(arrivals, key=lambda k: int(ids[k]))
    for r, event in zip(result, records(ctrl, "compare"), strict=True):
        r["ready"] = int(event["ready"])
        if policy is None and r["ordinary"]:
            assert r["ordinary"] == pending[0]
        if r["winner"] != "a":
            if policy is None:
                assert r["winner"] == pending[0]
            pending.remove(r["winner"])
    assert not pending and len(records(ctrl, "lend")) == len(arrivals)
    observed, _ = prices(ctrl)
    clashes = [x for x in result if x["move"] and x["ordinary"]]
    for x, obs in zip(clashes, observed, strict=True):
        assert (
            x["ms"] == obs["at_ms"] and x["gain"] == obs["current"] == obs["recorded"]
        )
        x.update(first_cp=obs["first_cp"], latest_cp=obs["latest_cp"])
    return result


def job_times(d, events, ctrl, begin, cfg, w):
    """Anchor requests, observed native starts, completions and admissions."""

    def stamp(event, key):
        return target(events, event, key)["mono"]

    grant_ms = {x["winner"]: x["ms"] for x in w["decisions"]}
    assert len(grant_ms) == len(w["decisions"])
    late = stamp("late", "z")
    for k, v in w["hard"].items():
        (need,) = grouped(ctrl, "demand", w["ids"][k])
        (registration,) = [
            r
            for r in records(ctrl, "standby")
            if r["owner"] == w["ids"][k] and r["action"] == "REGISTERED"
        ]
        assert get(d / k / "registered.json")["version"] == registration["version"]
        at = int(registration["ms"])
        assert at <= stamp("interrupt", k) // MS < int(need["ms"])
        if k in LATE:
            assert late // MS <= at
        v["registered_s"] = seconds(at * MS - begin)
        assert v["path"] == "pool"
        grant_ms[k] = int(need["ms"]) + v["offer_wait_ms"]
        v["grant_s"] = seconds(grant_ms[k] * MS - begin)
    w["late_ms"]["arrival_z"] = round((late - begin) / MS - cfg["late_ms"], 3)
    z = w["hard"]["z"]
    z["arrival_s"] = seconds(late - begin)
    assert begin + cfg["late_ms"] * MS <= late < stamp("interrupt", "z")
    assert get(d / "z/allocation.json")["hosts"] == ["v0011", "v0012", "v0013"]
    assert len(find(events, "complete_ack")) == len(w["ids"])
    for k, job in w["ids"].items():
        end = target(events, "finished", k)
        assert end["job"] == end["receipt"]["JobId"] == job
        assert end["mono"] < stamp("complete_ack", k)
        record = w["hard"].get(k) or w["normal"].get(k) or w["optional"]
        record.update(
            complete_request_s=seconds(end["mono"] - begin),
            complete_s=seconds(stamp("complete_ack", k) - begin),
        )
    for k, entry in w["normal"].items():
        start = target(events, "ordinary_start", k)
        grant = grant_ms[k]
        assert stamp("arrival", k) // MS <= grant <= start["mono"] // MS
        assert stamp("arrival", k) <= stamp("queued", k) < start["mono"]
        assert target(events, "queued", k)["receipt"]["JobId"] == w["ids"][k]
        assert (
            start["receipt"]["JobId"]
            == get(d / k / "demand.json")["job"]
            == w["ids"][k]
        )
        assert start["receipt"]["JobState"] == "RUNNING"
        assert start["receipt"]["JobName"] == "normal-" + k
        assert (
            start["receipt"]["NodeList"]
            == target(events, "finished", k)["receipt"]["NodeList"]
        )
        entry.update(
            steps=w["total_steps"][k],
            native_s=seconds(start["mono"] - begin),
            queued_s=seconds(stamp("queued", k) - begin),
        )
    return grant_ms


def stock(ctrl, begin, w):
    """Record actual inventory observations. Registration and a later stock
    observation can be separated by a controller tick."""
    observations, ready = [], set()
    guard = 1
    for line in ctrl.splitlines():
        for r in records(line, "state"):
            n = r["node"]
            assert (r["before"] == "READY") == (n in ready)
            ready.discard(n)
            if r["after"] == "READY":
                ready.add(n)
        for r in records(line, "protect"):
            assert int(r["previous"]) == guard
            guard = int(r["guard"])
        for r in records(line, "stock"):
            assert int(r["ready"]) == len(ready) <= 2 and int(r["guard"]) == guard
            observations.append(
                dict(
                    s=seconds(int(r["ms"]) * MS - begin),
                    ready=len(ready),
                    guard=guard,
                    spare=int(r["spare"]),
                    nodes=sorted(ready),
                )
            )
        for r in records(line, "compare"):
            assert int(r["guard"]) == guard and int(r["ready"]) == len(ready)
            assert r["node"] in ready and len(ready) > guard
    z = w["hard"]["z"]
    late = [r for r in observations if r["s"] >= z["registered_s"]]
    active = [r for r in late if r["guard"] == 1]
    assert active and active[0]["s"] <= z["demand_s"]
    released = next(r for r in late if r["s"] > active[-1]["s"] and r["guard"] == 0)
    assert z["grant_s"] <= released["s"] <= z["refill_s"]
    z.update(guard_seen_s=active[0]["s"], guard_off_s=released["s"])
    return observations


def cycles(events, ctrl, begin, w, grant_ms, demoted):
    """Chain same-host releases and admissions using the controller's actual order.

    A test is stamped immediately before sending PASS. The acknowledgement follows
    the locked controller callback, which can already have granted the same node.
    """
    live.inspections(events, ctrl)
    tests = {x["generation"]: x for x in find(events, "test")}
    acks = find(events, "pass_ack")
    assert len(acks) == len(tests)
    ack = {x["generation"]: x for x in acks}
    assert ack.keys() == tests.keys()
    checks = defaultdict(deque)
    for event in find(events, "check"):
        checks[event["node"]].append(event)
    complete = {x["key"]: x["mono"] for x in find(events, "complete_ack")}
    labels = {v: k for k, v in w["ids"].items()}
    granted = {x["winner"]: x for x in w["decisions"]} | w["hard"]
    assert grant_ms.keys() == granted.keys()
    state, occupied, previous = {}, {}, {}
    pool = set(POOL)
    received = set()
    result = []
    for r in records(ctrl, "state"):
        n, kind, action = r["node"], r["after"], r["reason"]
        assert n in POOL | {"v0002"}
        assert state.get(n, "NORMAL") == r["before"]
        state[n] = kind
        if action == "dedicated":
            assert n == "v0009" and labels[r["owner"]] == "c"
            occupied[n] = "c_lend"
        elif action == "return_pending":
            assert n == "v0002" and labels[r["owner"]] == "a"
            (retire,) = demoted
            pool.remove(retire)
            pool.add(n)
            occupied[n] = "a_old"
        elif kind in ("LEASED", "LENT"):
            key = labels[r["owner"]]
            assert r["before"] == "READY" and n in pool and n not in occupied
            assert key not in received and granted[key]["node"] == n
            assert (kind == "LENT") == (key in w["normal"])
            received.add(key)
            occupied[n] = key
            t = grant_ms[key]
            row = previous.get(n)
            if row:
                assert row["next_key"] is None
                assert tests[row["generation"]]["mono"] // MS <= t
                row.update(next_key=key, next_grant_s=seconds(t * MS - begin))
            else:
                assert n == "v0010"
            owner = row["owner"] if row else "initial"
            source = dict(
                source_generation=row["generation"] if row else None,
                source_test_s=row["test_s"] if row else None,
                source_pass_ack_s=row["pass_ack_s"] if row else None,
            )
            # A decision's 'source' already describes the forecast. Preserve it.
            if key in w["hard"]:
                granted[key].update(source=owner, **source)
            else:
                granted[key].update(grant_from=owner, **source)
            if key in w["normal"]:
                w["normal"][key].update(source=owner, **source)
        elif kind == "SUSPECT":
            owner = occupied.pop(n)
            start = checks[n].popleft()
            gen = start["generation"]
            passed, seen = tests[gen], ack[gen]
            assert start["mono"] < passed["mono"] < seen["mono"] and seen["node"] == n
            if owner not in ("a_old", "c_lend"):
                assert grant_ms[owner] * MS < complete[owner] < start["mono"]
            row = dict(
                node=n,
                owner=owner,
                reason=action,
                generation=gen,
                check_s=seconds(start["mono"] - begin),
                test_s=seconds(passed["mono"] - begin),
                pass_ack_s=seconds(seen["mono"] - begin),
                delay_ms=start["delay"],
                next_key=None,
                next_grant_s=None,
                demoted=False,
            )
            previous[n] = row
            result.append(row)
        elif action == "handover_normal":
            assert (
                n in demoted
                and n not in pool
                and r["before"] == "READY"
                and kind == "NORMAL"
            )
            assert previous[n]["owner"] == "a"
            previous[n]["demoted"] = True
    assert received == granted.keys() and not occupied and not any(checks.values())
    assert {n for n, h in state.items() if h == "READY"} == pool and len(pool) == 2
    assert {x["node"] for x in result if x["demoted"]} == set(demoted)
    assert len(result) == w["returns"] == len(tests)
    for key, entry in w["normal"].items():
        (row,) = [x for x in result if x["owner"] == key]
        assert row["reason"] == "ordinary_finished" and row["node"] == entry["node"]
        entry.update(
            {
                k: row[k]
                for k in (
                    "check_s",
                    "test_s",
                    "pass_ack_s",
                    "next_key",
                    "next_grant_s",
                    "generation",
                )
            }
        )
    return sorted(result, key=lambda x: x["generation"])


def checked_wave(path, arm, hist, ref, cfg, *, audit, scenario, policy):
    """Common native receipts and training lineage for one continuous stream."""
    slow = arm.startswith("l")
    d, ctrl = live.checked_controller(path, arm, len(cfg["faults"]))
    demoted = [
        x["node"] for x in records(ctrl, "state") if x["reason"] == "handover_normal"
    ]
    w = e0.wave(
        d,
        arm,
        cfg,
        hist,
        ref,
        audit=audit,
        review_delay=live.long_delay if slow else None,
        late_rigid=LATE,
        demoted=demoted,
    )
    assert w["review_ms"].get("14000", 0) == int(slow)
    if slow:
        assert w["hard"]["c"]["node"] == "v0009"
    events = rows(d / "events.jsonl")
    begin = get(d / "window.json")["start_ns"]
    cp, pre, activated = live.handover(d, w, arm, ctrl, ref)
    assert demoted == ([get(d / "a/next/allocation.json")["hosts"][1]] if cp else [])
    grant_ms = job_times(d, events, ctrl, begin, cfg, w)
    w["stock"] = stock(ctrl, begin, w)
    w["cycles"] = cycles(events, ctrl, begin, w, grant_ms, demoted)
    opening, x, *_ = w["decisions"]
    assert opening["winner"] == "b" and (x["move"], x["ordinary"]) == ("a", "d")
    assert w["steps"] == {k: v[cfg["window_s"]] for k, v in w["per_job_curve"].items()}
    assert w["total_steps"] == {k: v[-1] for k, v in w["per_job_curve"].items()}
    assert w["cumulative_steps"][-1] == sum(w["total_steps"].values())
    w["comparison"] = dict(
        scenario=scenario,
        policy=policy,
        dispatch_s=x["s"],
        winner=x["winner"],
        baseline=x["baseline"],
        incoming_ms=x.get("eta"),
        first_node=x["node"],
        latest_cp=x["latest_cp"],
        loaded_cp=cp,
        retired_step=pre,
        replayed=pre - cp if cp else 0,
        activate_s=seconds(activated - begin) if activated else None,
        moved=w["optional"]["changed"],
    )
    return w


def wave(path, arm, hist, ref):
    return checked_wave(
        path,
        arm,
        hist,
        ref,
        inputs("w0", dict(replace=3277, shrink=150), arm),
        audit=decisions,
        scenario="long_review" if arm.startswith("l") else "deferred",
        policy="fixed12" if arm[1] == "F" else "finish",
    )


def block(i, check=False):
    order = ORDERS[i]
    p = ARCHIVE / f"round{i}"
    result, ref, hist = live.checked_build(
        p, order, check, lambda kit, _: extend(kit, i)
    )
    trials = {arm: wave(result / arm, arm, hist, ref) for arm in order}
    return dict(order=list(order), calibration=hist, trials=trials)


def matched_blocks(archive, orders, indices, run_block, check):
    blocks = {}
    common = versions = None
    for i in indices:
        name = f"round{i}"
        blocks[name] = run_block(i, check)
        p = archive / name
        installed = (p / "result/versions.txt").read_bytes()
        hashes = {
            path: h
            for h, path in (
                line.split("  ", 1)
                for line in (p / "kit.sha256").read_text().splitlines()
            )
        }
        # The trial order is the only deliberate difference between input kits.
        with tarfile.open(p / "inputs.tgz") as src:
            script = src.extractfile("cluster/isolated.sh").read().decode()
        declaration = "trials=(calibrate " + " ".join(orders[i]) + ")"
        assert script.count(declaration) == 1
        hashes["cluster/isolated.sh"] = script.replace(
            declaration, "trials=(calibrate)"
        )
        if common is None:
            common, versions = hashes, installed
        assert versions == installed and common == hashes
    return blocks


def report(indices, check=False):
    assert [x[:2] for x in ORDERS[2]] == [x[:2] for x in reversed(ORDERS[1])]
    return dict(
        window_s=inputs("w0", {}, ORDERS[1][0])["window_s"],
        samples_per_update=e0.BATCH,
        followers=list(FOLLOW),
        blocks=matched_blocks(ARCHIVE, ORDERS, indices, block, check),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rounds", type=int, choices=tuple(ORDERS), default=len(ORDERS))
    cli.add_argument("--check-sources", action="store_true")
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    result = report(range(1, args.rounds + 1), args.check_sources)
    data = json.dumps(result, indent=2) + "\n"
    if args.write:
        TARGET.write_text(data)
    elif args.rounds == len(ORDERS):
        assert TARGET.read_text() == data, TARGET
    for b in result["blocks"].values():
        for arm, w in b["trials"].items():
            print(
                arm,
                "first",
                w["comparison"]["winner"],
                "checks",
                w["returns"],
                "last",
                w["last_update_s"],
                "drained",
                w["drained_s"],
                "samples/s",
                w["useful_sps"],
            )
