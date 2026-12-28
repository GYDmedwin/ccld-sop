"""Replay native PriorityTier, tie breaks, CM outcomes and health gates."""

import argparse
import json

from experiments.eta_live import verify as live
from experiments.eta_stream import verify as stream
from experiments.priority import package
from experiments.priority.config import ORDERS, inputs
from experiments.q3_joint.verify import find, grouped, only, records, rows, target

ARCHIVE = stream.ARCHIVE.parent / "CCLD-Priority"
TARGET = stream.TARGET.with_name("priority.json")
TIERS = dict(standard=1, emulated=2, urgent=3)
POLICIES = dict(I="independent", C="coordinated")
SCENES = dict(p="deferred", l="long_review")
MS = stream.MS


def partitions(raw):
    """Use the controller's partition inventory, independent of dispatch logs."""
    tiers, nodes = {}, set()
    for line in raw.splitlines():
        if not line.strip():
            continue
        r = dict(t.split("=", 1) for t in line.split() if "=" in t)
        name = r["PartitionName"]
        assert name not in tiers
        tiers[name] = int(r["PriorityTier"])
        nodes.add(r["Nodes"])
        assert int(r["TotalNodes"]) == 13 and r["State"] == "UP"
    assert tiers == TIERS and len(nodes) == 1
    return tiers


def inventory(arm, events, cfg, hist):
    """Link the business policy to each native job through release and completion."""
    native = only(events, "partitions")
    assert native["mono"] < only(events, "begin")["mono"]
    tiers = partitions(native["raw"])
    initial, final = find(events, "snapshot")
    jobs = {}
    for key, last in final["jobs"].items():
        finish = target(events, "finished", key)["receipt"]
        expected = "emulated"
        receipts = [last, finish]
        extra = {}
        if key in cfg["arrivals"]:
            if arm[2] == "A":
                expected = "standard"
            elif arm[2] == "D" and key == "d":
                expected = "urgent"
            queued = target(events, "queued", key)
            q = queued["receipt"]
            receipts.extend([q, target(events, "ordinary_start", key)["receipt"]])
            # --hold sets Priority=0. The partition still has its own tier.
            assert q["JobState"] == "PENDING" and int(q["Priority"]) == 0
            profile, us, boot, cap, submitted = q["Comment"].split(":")
            assert profile == "WORK5" and (int(us), int(boot), int(cap)) == (
                hist["ordinary_us"],
                hist["boot_ms"],
                cfg["arrivals"][key][1],
            )
            assert 0 < int(submitted) <= target(events, "arrival", key)["mono"] // MS
            extra.update(
                submitted_ms=int(submitted),
                queued_ms=queued["mono"] // MS,
                held_priority=int(q["Priority"]),
            )
        elif key in initial["jobs"]:
            receipts.append(initial["jobs"][key])
        assert all(
            r["JobId"] == last["JobId"] and r["Partition"] == expected for r in receipts
        )
        assert finish["JobState"] == "RUNNING" and int(finish["Priority"]) > 0
        jobs[key] = dict(
            partition=last["Partition"],
            tier=tiers[last["Partition"]],
            running_priority=int(finish["Priority"]),
            **extra,
        )
    return dict(tiers=tiers, jobs=jobs)


def select(arm, event, move, ordinary, baseline, evidence):
    """Return None only when the existing ETA comparison must decide."""
    if not move or not ordinary:
        if move and arm[1] == "C":
            assert baseline == move
        return move or ordinary, "single"
    a, b = evidence["move_tier"], evidence["ordinary_tier"]
    if a != b:
        return (move if a > b else ordinary), "tier"
    if arm[1] == "I":
        earlier = evidence["created"] < evidence["submitted"]
        return (move if earlier else ordinary), "fcfs"
    if int(event["ready"]) > int(event["guard"]) + 1:
        return baseline, "surplus"
    return None, "finish"


def decisions(arm, ctrl, ids, hist, log, cfg, begin, arrivals, *, jobs):
    """Reconstruct the contender set and compare each tier to native receipts."""
    assert len(records(ctrl, "priority")) == len(records(ctrl, "compare"))
    pending = set(arrivals)

    def policy(prefix, event, move, ordinary, baseline):
        # The same node can be granted many times. Match the adjacent record
        # by time, both job IDs and the eventual winner as well.
        last = prefix.rsplit("SOP_ASYNC ", 1)[1]
        (trace,) = records("SOP_ASYNC " + last, "priority")
        assert all(
            trace[k] == event[k] for k in ("ms", "node", "move", "ordinary", "winner")
        )
        assert int(trace["local"]) == int(arm[1] == "I")
        at = int(event["ms"])
        # Only the consented peer can take C's dedicated node. For subsequent
        # public grants, account for the time each ordinary job became pending.
        bound = [
            r["peer"]
            for r in records(prefix, "standby")
            if r["action"] == "CONSENT" and r["node"] == event["node"]
        ]
        if records(prefix, "settle"):
            bound = []
        eligible = [
            k
            for k in pending
            if (jobs[k]["queued_ms"] < at or k == ordinary)
            and (not bound or ids[k] in bound)
        ]
        head = min(
            eligible, key=lambda k: (-jobs[k]["tier"], int(ids[k])), default=None
        )
        assert ordinary == head
        active = grouped(prefix, "decision", ids["a"])
        offered = bool(active and active[-1]["status"] == "QUEUED" and not bound)
        assert offered == bool(move)
        evidence = dict(
            move_tier=jobs[move]["tier"] if move else 0,
            ordinary_tier=jobs[ordinary]["tier"] if ordinary else 0,
            created=int(records(prefix, "price")[0]["ms"]) if move else 0,
            submitted=jobs[ordinary]["submitted_ms"] if ordinary else 0,
        )
        assert all(int(trace[k]) == v for k, v in evidence.items())
        pick, reason = select(arm, event, move, ordinary, baseline, evidence)
        if event["winner"] != ids["a"]:
            pending.remove(ordinary)
        return pick, dict(evidence, reason=reason)

    result = stream.decisions(
        arm, ctrl, ids, hist, log, cfg, begin, arrivals, policy=policy
    )
    assert not pending
    return result


def wave(path, arm, hist, ref):
    cfg = inputs("w0", dict(replace=3277, shrink=150), arm)
    evidence = inventory(arm, rows(path / "w0/events.jsonl"), cfg, hist)
    w = stream.checked_wave(
        path,
        arm,
        hist,
        ref,
        cfg,
        audit=lambda *args: decisions(*args, jobs=evidence["jobs"]),
        scenario=SCENES[arm[0]],
        policy=POLICIES[arm[1]],
    )
    assert len(w["ids"]) == 14 and w["ids"].keys() == evidence["jobs"].keys()
    w["comparison"]["priority"] = arm[2]
    w["priority"] = evidence
    return w


def block(i, check=False):
    order = ORDERS[i]
    result, ref, hist = live.checked_build(
        ARCHIVE / f"round{i}", order, check, lambda kit, _: package.extend(kit, i)
    )
    trials = {arm: wave(result / arm, arm, hist, ref) for arm in order}
    return dict(order=list(order), calibration=hist, trials=trials)


def report(indices, check=False):
    cells = []
    for i, order in ORDERS.items():
        for a, b in (order[:2], order[2:]):
            assert a[0] == b[0] and a[2:] == b[2:] and a[3:] == str(i)
            assert {a[1], b[1]} == POLICIES.keys()
            cells.append((a[0], a[2]))
    assert sorted(cells) == sorted((s, p) for s in SCENES for p in "ADT")
    return dict(
        window_s=inputs("w0", {}, ORDERS[1][0])["window_s"],
        samples_per_update=stream.e0.BATCH,
        followers=list(stream.FOLLOW),
        blocks=stream.matched_blocks(ARCHIVE, ORDERS, indices, block, check),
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
    for batch in result["blocks"].values():
        for arm, w in batch["trials"].items():
            x = w["decisions"][1]
            print(arm, x["winner"], x["reason"], w["returns"], w["useful_sps"])
