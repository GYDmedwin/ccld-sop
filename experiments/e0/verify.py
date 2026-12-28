"""Paired E0. Reconstruct useful updates from the final training lineage only."""

import argparse
from bisect import bisect_right
from collections import Counter
import csv, io
import tarfile
from pathlib import Path
from statistics import mean, median
import json

from experiments.e0.config import ARMS, WAVES, WINDOW, inputs
from experiments.e0.package import extend
from experiments.q3_joint.verify import (
    ROOT,
    get,
    rows,
    only,
    find,
    target,
    seconds,
    reference,
    calibration,
    optional,
    ordinary,
    check_inventory,
    records,
    grouped,
    stream,
    WIDTH,
    priced_gain,
    lifecycle,
    audited_group,
)
from experiments.q33.verify import recovery
from experiments.q35.verify import receipt

MS = 10**6
SEC = 10**9
BATCH = 6
ORDER = {"forward": ARMS, "reverse": ARMS[::-1]}
GUARD_TWO = {"guard-two": ("joint", "live", "local")}
OUT = ROOT.parent / "outputs/CCLD-E0"
JOBS = "ahcbd"


def ledger(clocks, begin, t):
    """Closed right edge, open left edge. Do not charge drain time to an arm."""
    return {
        k: bisect_right(v, begin + t * SEC) - bisect_right(v, begin)
        for k, v in clocks.items()
    }


def winner(arm, r, gain, work):
    a, b = r["move"], r["ordinary"]
    assert a != "0" or b != "0"
    if arm == "local":
        move = a != "0" and (b == "0" or int(r["created"]) < int(r["submitted"]))
    else:
        move = gain > work
    answer = a if move else b
    assert answer != "0"
    return answer


def decisions(arm, control, ids, hist, log, cfg, begin, arrivals):
    name = {v: k for k, v in ids.items()} | {"0": None}
    choices = []
    for x, y in zip(records(control, "e0"), records(control, "compare"), strict=True):
        assert x["arm"] == arm
        assert all(x[k] == y[k] for k in ("ms", "node", "move", "ordinary", "winner"))
        assert int(y["ready"]) > int(y["guard"]) and int(y["window"]) == 12000
        a, b = name[x["move"]], name[x["ordinary"]]
        cap = cfg["arrivals"][b][1] if b else 0
        work = min(cap, max(0, 12000 - hist["boot_ms"]) * 1000 // hist["ordinary_us"])
        assert work == int(y["work"])
        if b:
            assert int(x["submitted"]) <= arrivals[b] // MS <= int(x["ms"])
        gain = 0
        if a:
            assert a == "a"
            assert 0 < int(x["created"]) <= int(x["ms"])
            gain = priced_gain(control, log, y, hist, cap)
            assert int(y["gain"]) == (1 if arm == "local" else gain)
            first = next(
                row for row in records(control, "price") if row["job"] == x["move"]
            )
            assert int(first["ms"]) == int(x["created"])
        else:
            assert int(y["gain"]) == 0
        if b and x["winner"] == x["ordinary"]:
            assert any(
                y["node"] == x["node"] and y["ms"] == x["ms"]
                for y in grouped(control, "lend", x["ordinary"])
            )
        else:
            assert any(
                y["node"] == x["node"] and y["status"] == "OFFER"
                for y in grouped(control, "decision", x["move"])
            )
        assert x["winner"] == winner(arm, x, gain, work)
        choices.append(
            dict(
                s=seconds(int(x["ms"]) * MS - begin),
                node=x["node"],
                move=a,
                ordinary=b,
                winner=name[x["winner"]],
                earlier=(
                    ("a" if int(x["created"]) < int(x["submitted"]) else b)
                    if a and b
                    else None
                ),
                gain=gain if arm != "local" and a else None,
                reconstructed_gain=gain if a else None,
                work=work,
                protected=int(y["guard"]),
            )
        )
    return choices


def wave(
    d,
    arm,
    cfg,
    hist,
    ref,
    *,
    audit=decisions,
    review_delay=None,
    late_rigid=None,
    demoted=(),
):
    assert get(d / "provision.json") == cfg
    events = rows(d / "events.jsonl")
    ctrl = (d / "controller.log").read_text()
    rigid = {"h": ("v0004", "v[0003,0005]"), "c": ("v0007", "v[0006,0008]")}
    if late_rigid:
        assert not rigid.keys() & late_rigid.keys()
        rigid.update(late_rigid)
    names = ("a", *rigid, *cfg["arrivals"]) if late_rigid else JOBS
    window = cfg["window_s"] if late_rigid else WINDOW
    ids, stamp, end, returns = lifecycle(
        events, ctrl, cfg, down={n for n, _ in rigid.values()}, demoted=demoted
    )
    assert set(ids) == set(names)
    begin = get(d / "window.json")["start_ns"]
    assert stamp >= begin
    initial = find(events, "snapshot")[0]
    assert initial["jobs"].keys() == {"h", "c", "a"}
    assert len(initial["nodes"]) == 13
    assert {k: j["NodeList"] for k, j in initial["jobs"].items()} == {
        "h": "v[0003-0005]",
        "c": "v[0006-0009]",
        "a": "v[0001-0002]",
    }
    for i in range(1, 14):
        status, gres, role = initial["nodes"][f"v{i:04d}"]
        assert (status, gres) == (
            ("ALLOCATED", "gpu:8") if i <= 9 else ("IDLE", "gpu:0")
        )
        if i == 10:
            assert role == "SOP2/READY/0"
        elif i > 10:
            assert role in (None, "SOP2/NORMAL/0")
    assert all(int(x["node"][1:]) <= 10 for x in find(events, "check"))
    for item in find(events, "check"):
        fast = (
            item["node"] == "v0009"
            and item["mono"] < target(events, "finished", "b")["mono"]
        )
        expected = cfg["review_ms" if fast else "return_ms"]
        if review_delay is not None:
            expected = review_delay(item, events, expected)
        assert item["delay"] == expected
    assert {x["node"] for x in find(events, "inject")} == {n for n, _ in rigid.values()}
    assert len(find(events, "inject")) == len(rigid)
    jobs, clocks, normal, arrivals = {}, {}, {}, {}
    rules = dict(cfg, private={k: k == "c" for k in rigid}, allow=True)
    jitters = {}
    for k, (lost, nodes) in rigid.items():
        allocation = get(d / k / "allocation.json")
        assert allocation["start_ms"] == cfg["start_ms"] and allocation["tiles"] == 1
        assert allocation["context"] == 0 and allocation["lendable"] == (k == "c")
        assert get(d / k / "window.json")["end_ns"] == begin + cfg["end"][k] * MS
        assert get(d / k / "state.json")["hosts"][1] == lost
        eligible = {"v0009", "v0010"}
        if late_rigid and k in late_rigid:
            eligible.add("v0002")
            eligible.difference_update(demoted)
        clocks[k], j = recovery(d / k, events, begin, rules, ctrl, spares=eligible)
        receipt(d, k, j, events, ctrl, begin, retained=nodes)
        assert j["job"] == ids[k] and j["after_updates"] > 0
        assert (
            get(d / k / "process_exit.json")["pid"]
            == get(d / k / "state.json")["pids"]["1"]
        )
        delivered = [
            x for x in grouped(ctrl, "decision", ids[k]) if x["status"] == "DELIVERED"
        ]
        if j["path"] == "pool":
            (native,) = delivered
            j["delivery_wait_ms"] = int(native["elapsed_ms"])
            assert j["delivery_wait_ms"] >= j["offer_wait_ms"]
        else:
            assert not delivered
            j["delivery_wait_ms"] = 0  # already in the original allocation
        j["first_past_stop"] = (
            clocks[k][-j["after_updates"]] > begin + cfg["end"][k] * MS
        )
        if j["first_past_stop"]:
            assert j["after_updates"] == 1
        jobs[k] = j
        jitters[k] = round(
            (target(events, "interrupt", k)["mono"] - begin) / MS - cfg["faults"][k], 3
        )
    for k, (at, limit) in cfg["arrivals"].items():
        arrivals[k] = arrival = target(events, "arrival", k)["mono"]
        jitters[k] = round((arrival - begin) / MS - at, 3)
        start = target(events, "ordinary_start", k)
        (grant,) = grouped(ctrl, "lend", ids[k])
        assert grant["node"] == start["receipt"]["NodeList"]
        clocks[k] = v = ordinary(d / k, ref)
        assert (
            arrival
            < start["mono"]
            < v[0]
            <= v[-1]
            < target(events, "finished", k)["mono"]
        )
        assert len(v) == limit
        normal[k] = dict(
            node=grant["node"],
            arrival_s=seconds(arrival - begin),
            wait_s=seconds(v[0] - arrival),
            first_s=seconds(v[0] - begin),
            admitted_s=seconds(int(grant["ms"]) * MS - begin),
            finished_by_window=v[-1] <= begin + window * SEC,
            started_by_window=v[0] <= begin + window * SEC,
            finish_s=seconds(v[-1] - begin),
        )
    assert min(jitters.values()) >= 0
    owner = rows(d / "c/standby.jsonl")
    reg = only(owner, "register")
    assert reg["spare"] == "v0009" and reg["lendable"]
    loans = [x for x in records(ctrl, "loan") if x["owner"] == ids["c"]]
    if jobs["c"]["path"] == "local":
        assert not loans and not find(owner, "consent")
    else:
        consent = only(owner, "consent")
        assert consent["version"] == reg["version"] and consent["node"] == "v0009"
        assert consent["peer"] == only(owner, "released")["peer"] == ids["b"]
        assert any(
            x["owner"] == ids["c"]
            and x["version"] == reg["version"]
            and x["peer"] == ids["b"]
            and x["action"] == "CONSENT"
            and int(x["ms"]) <= int(loans[0]["ms"])
            for x in records(ctrl, "standby")
        )
        assert loans and all(
            x["node"] == "v0009"
            and x["version"] == reg["version"]
            and x["borrower"] == consent["peer"]
            for x in loans
        )
        (settled,) = [x for x in records(ctrl, "settle") if x["owner"] == ids["c"]]
        assert settled["replacement"] == jobs["c"]["node"]
        assert (
            settled["version"] == reg["version"]
            and settled["request"] == jobs["c"]["request"]
        )
    log, clocks["a"], move = optional(d / "a", ref, hist)
    assert get(d / "a/allocation.json")["delay_ms"] == 112
    assert cfg["updates"] == len(clocks["a"])
    if move["changed"]:
        check_inventory(d / "a", get(d / "a/cm-plan.json")["target"])
    else:
        # In the fixed-two follow-up A withdraws its optional bid before it
        # finishes training. Do not attribute the post-withdrawal tail to queuing.
        withdrawn = only(log, "cancel")
        decisions_a = grouped(ctrl, "decision", ids["a"])
        assert [r["status"] for r in decisions_a] == ["QUEUED", "NO_CAPACITY"]
        assert all(x["request"] == withdrawn["request"] for x in decisions_a)
        assert decisions_a[-1]["reason"] == "cancelled"
        assert move["first_queue_ns"] < withdrawn["mono"] < clocks["a"][-1]
        move.update(
            withdrawn_s=seconds(withdrawn["mono"] - begin),
            reason=withdrawn["reason"],
            updates_during_wait=sum(
                move["first_queue_ns"] < t < withdrawn["mono"] for t in clocks["a"]
            ),
        )
    move["queue_s"] = seconds(move.pop("first_queue_ns") - begin)
    move["fault_s"] = seconds(
        only(rows(d / "a/transport-1.jsonl"), "reconnected")["mono"] - begin
    )
    move["finish_s"] = seconds(clocks["a"][-1] - begin)
    assert not grouped(ctrl, "demand", ids["a"])
    assert all(x["node"] in ("v0009", "v0010", "v0002") for x in records(ctrl, "lend"))
    choices = audit(arm, ctrl, ids, hist, log, cfg, begin, arrivals)
    assert set(x["winner"] for x in choices) == set(normal) | (
        {"a"} if move["changed"] else set()
    )
    for v in clocks.values():
        assert v == sorted(set(v)) and begin < v[0] and v[-1] <= end
    counts = ledger(clocks, begin, window)
    horizon = max(window, (end - begin + SEC - 1) // SEC) if late_rigid else 60
    curve = [ledger(clocks, begin, t) for t in range(horizon + 1)]
    assert curve[window] == counts
    checks = Counter(x["delay"] for x in find(events, "check"))
    return dict(
        name=cfg["name"],
        ids=ids,
        hard=jobs,
        optional=move,
        normal=normal,
        decisions=choices,
        late_ms=jitters,
        returns=returns,
        steps=counts,
        useful_sps=round(sum(counts.values()) * BATCH / window, 3),
        cumulative_steps=[sum(x.values()) for x in curve],
        per_job_curve={k: [x[k] for x in curve] for k in names},
        review_ms={str(k): n for k, n in checks.items()},
        total_steps={k: len(v) for k, v in clocks.items()},
        last_update_s=seconds(max(v[-1] for v in clocks.values()) - begin),
        drained_s=seconds(end - begin),
    )


def block(p, order, check, fixed):
    result = audited_group(
        p, order, check, lambda kit, names: extend(kit, names, fixed=fixed), not check
    )
    ref = reference(0)
    hist = calibration(result / "calibrate", ref)
    arms = {}
    build = (result / "build-run.log").read_text().splitlines()
    assert [x for x in build if x.startswith("START ")] == ["START calibrate"] + [
        "START " + k for k in order
    ]
    assert build.count("BUILD_OK") == 1
    assert build.count("ASYNC_COMPLETE") == len(order) + 1
    start = get(result / order[0] / "w0/provision.json")["start_ms"]
    for arm in order:
        folder = result / arm
        control = (folder / "controller.log").read_text()
        assert records(control, "online") == [
            dict(width=str(WIDTH), fixed=str(fixed * int(arm != "live")))
        ]
        (config,) = records(control, "config")
        assert int(config["budget"]) == 2 and int(config["guard"]) == fixed * int(
            arm != "live"
        )
        versions = stream(control, expected=2 * len(WAVES))
        target_count = fixed if arm != "live" else 0
        assert (folder / "limits").read_text().strip() == f"2 {target_count} adaptive"
        seq = [x.split() for x in (folder / "sequence").read_text().splitlines()]
        assert [x[:3] for x in seq] == [
            ["WAVE", arm, f"w{i}"] for i in range(len(WAVES))
        ]
        assert len({x[-1] for x in seq}) == 1
        waves = []
        for i in range(len(WAVES)):
            d = folder / f"w{i}"
            assert (d / "controller.log").read_text() in control
            w = wave(d, arm, inputs(d.name, start), hist, ref)
            first_arrival = (
                target(rows(d / "events.jsonl"), "arrival", "b")["mono"] // MS
            )
            at_arrival = [v for v in versions if v[0] <= first_arrival]
            # Demand quantile before either interrupt in this batch.
            w["target_at_b"] = (
                fixed
                if arm != "live"
                else (
                    at_arrival[-1][-1] if at_arrival and sum(at_arrival[-1][1]) else 2
                )
            )
            if i:
                assert min(map(int, w["ids"].values())) > max(
                    map(int, waves[-1]["ids"].values())
                )
            waves.append(w)
            print(p.name, arm, w["name"], w["steps"], w["useful_sps"], flush=True)
        arms[arm] = dict(waves=waves, targets=[v[2] for v in versions])
    return dict(order=list(order), calibration=hist, arms=arms)


def summarize(waves):
    """No unweighted mean of speedups. Blocks have equal measured wall time."""
    n = len(waves)
    per_job = {k: sum(w["steps"][k] for w in waves) for k in JOBS}
    steps = sum(per_job.values())
    shortages = [j for w in waves for j in w["hard"].values()]
    waits = [j["offer_wait_ms"] for j in shortages]
    gaps = [j["gap_s"] for j in shortages]
    normal = [j["wait_s"] for w in waves for j in w["normal"].values()]
    delayed = sum(
        not j["started_by_window"] for w in waves for j in w["normal"].values()
    )
    full = {k: sum(w["total_steps"][k] for w in waves) for k in JOBS}
    contests = [x for w in waves for x in w["decisions"] if x["move"] and x["ordinary"]]
    return dict(
        waves=n,
        total_rechecks_by_delay_ms={
            str(t): sum(w["review_ms"].get(str(t), 0) for w in waves)
            for t in (750, 3900)
        },
        seconds=WINDOW * n,
        steps_by_job=per_job,
        steps=steps,
        samples=steps * BATCH,
        samples_s=round(steps * BATCH / (WINDOW * n), 4),
        hard=len(waits),
        local=sum(j["path"] == "local" for j in shortages),
        mean_offer_ms=round(mean(waits), 2),
        max_offer_ms=max(waits),
        offer_over_s={str(t): sum(x > 1000 * t for x in waits) for t in (1, 3, 5)},
        mean_delivery_ms=round(mean(x["delivery_wait_ms"] for x in shortages), 2),
        max_delivery_ms=max(x["delivery_wait_ms"] for x in shortages),
        late_recoveries=sum(j["first_past_stop"] for j in shortages),
        mean_gap_s=round(mean(gaps), 3),
        max_gap_s=max(gaps),
        ordinary=len(normal),
        first_after_window=delayed,
        ordinary_unfinished=sum(
            not j["finished_by_window"] for w in waves for j in w["normal"].values()
        ),
        end_of_last_update_s=[w["last_update_s"] for w in waves],
        mean_last_update_s=round(mean(w["last_update_s"] for w in waves), 3),
        mean_ordinary_wait_s=round(mean(normal), 3),
        max_ordinary_wait_s=max(normal),
        median_ordinary_wait_s=round(median(normal), 3),
        remaining={k: full[k] - x for k, x in per_job.items()},
        moved=sum(w["optional"]["changed"] for w in waves),
        discarded=sum(w["optional"].get("replayed", 0) for w in waves),
        contests=len(contests),
        wins=dict(Counter(x["winner"] for x in contests)),
        returns=sum(w["returns"] for w in waves),
        latest_event_lag_ms=max(max(w["late_ms"].values()) for w in waves),
        cumulative_steps=[
            sum(w["cumulative_steps"][s] for w in waves) for s in range(61)
        ],
    )


def paired(arms):
    result = {}
    for base, alt in (("local", "joint"), ("joint", "live"), ("local", "live")):
        a, b = arms[base], arms[alt]
        assert a["seconds"] == b["seconds"]
        delta = {k: b["steps_by_job"][k] - a["steps_by_job"][k] for k in JOBS}
        result[alt + "_vs_" + base] = dict(
            added_steps=delta,
            net_steps=sum(delta.values()),
            delta_samples_s=round(sum(delta.values()) * BATCH / a["seconds"], 4),
            percent=round(100 * sum(delta.values()) / a["steps"], 4),
        )
    return result


def report(root, check, order=ORDER, fixed=1):
    data = {}
    by_arm = {a: [] for a in ARMS}
    for key, names in order.items():
        p = root / key
        data[key] = block(p, names, check, fixed)
        for arm, x in data[key]["arms"].items():
            by_arm[arm] += x["waves"]
        data[key]["comparisons"] = paired(
            {a: summarize(x["waves"]) for a, x in data[key]["arms"].items()}
        )
    totals = {a: summarize(w) for a, w in by_arm.items()}
    scenes = {}
    for cfg in WAVES:
        scene = cfg["name"]
        parts = {
            a: summarize([w for w in waves if w["name"] == scene])
            for a, waves in by_arm.items()
        }
        scenes[scene] = dict(
            samples_s={a: x["samples_s"] for a, x in parts.items()},
            comparisons=paired(parts),
        )
    return dict(
        fixed=fixed,
        window_s=WINDOW,
        batch=BATCH,
        inputs=list(WAVES),
        blocks=data,
        summary=totals,
        comparisons=paired(totals),
        scenes=scenes,
    )


def experiment(root, check):
    # The fixed-two follow-up must differ only in order and the fixed target.
    reference_inputs = None
    versions = (root / "forward/result/versions.txt").read_bytes()
    for key in (*ORDER, *GUARD_TWO):
        p = root / key
        assert (p / "result/versions.txt").read_bytes() == versions
        assert (
            (p / "accounting.txt")
            .read_text()
            .strip()
            .endswith("|cpu=12,mem=32G,node=1|0:0")
        )
        assert "CPU_ONLY_STEP" in (p / "job.log").read_text()
        with tarfile.open(p / "inputs.tgz") as src:
            contents = {
                m.name: src.extractfile(m).read()
                for m in src
                if m.isfile() and m.name != "kit.sha256"
            }
        order = (ORDER | GUARD_TWO)[key]
        actual = ("trials=(calibrate " + " ".join(order) + ")").encode()
        assert contents["cluster/isolated.sh"].count(actual) == 1
        contents["cluster/isolated.sh"] = contents["cluster/isolated.sh"].replace(
            actual, b"trials=(calibrate)"
        )
        if key in GUARD_TWO:
            contents["cluster/config.py"] = contents["cluster/config.py"].replace(
                b"print(2, 2 * int(name in", b"print(2, int(name in"
            )
        if reference_inputs is None:
            reference_inputs = contents
        assert contents == reference_inputs
    data = report(root, check)
    data["fixed_two"] = report(root, check, GUARD_TWO, 2)
    return data


def compact(data):
    """One row per observed batch, suitable for paired analysis."""
    target = io.StringIO()
    writer = csv.writer(target, lineterminator="\n")
    writer.writerow(
        [
            "run",
            "arm",
            "scene",
            "target_at_b",
            "samples_s",
            *[k + "_steps" for k in JOBS],
            "h_offer_ms",
            "c_offer_ms",
            "c_path",
            "h_gap_s",
            "c_gap_s",
            "b_wait_s",
            "d_wait_s",
            "a_discarded",
            "last_update_s",
            "checks",
        ]
    )
    for trial in [data, data["fixed_two"]]:
        for key, block in trial["blocks"].items():
            for arm in ARMS:
                for w in block["arms"][arm]["waves"]:
                    h, c = w["hard"]["h"], w["hard"]["c"]
                    writer.writerow(
                        [
                            key,
                            arm,
                            w["name"],
                            w["target_at_b"],
                            w["useful_sps"],
                            *[w["steps"][k] for k in JOBS],
                            h["offer_wait_ms"],
                            c["offer_wait_ms"],
                            c["path"],
                            h["gap_s"],
                            c["gap_s"],
                            w["normal"]["b"]["wait_s"],
                            w["normal"]["d"]["wait_s"],
                            w["optional"].get("replayed", 0),
                            w["last_update_s"],
                            w["returns"],
                        ]
                    )
    return target.getvalue()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-sources", action="store_true")
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = experiment(args.root, args.check_sources)
    path = ROOT / "results/e0.json"
    if args.write:
        path.with_suffix(".csv").write_text(compact(data))
        path.write_text(json.dumps(data, indent=2) + "\n")
    else:
        assert data == get(path)
        assert path.with_suffix(".csv").read_text() == compact(data)
    print("Verified", data["comparisons"])
