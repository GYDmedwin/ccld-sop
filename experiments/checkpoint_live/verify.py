"""Reconstruct paired allocation interventions from isolated, executed E0 waves."""

from bisect import bisect_right
from dataclasses import replace
import argparse
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import tarfile
from experiments.e0 import verify as base
from experiments.q32.verify import pair
from experiments.q3_joint.verify import (
    grouped,
    seconds,
    stream,
    rows,
    only,
    records,
    get,
)
from experiments.information.verify import Quote, project
from experiments.checkpoint_live.package import ROOT, ORDERS, package

ARCHIVE = ROOT.parent / "outputs/CCLD-Checkpoint-Live"
TARGET = ROOT / "results/checkpoint-live"
MS = 10**6


def allocation(arm, ctrl, ids, hist, log, cfg, begin, arrivals):
    names = {v: k for k, v in ids.items()} | {"0": None}
    choices = []
    for x, y in zip(records(ctrl, "e0"), records(ctrl, "compare"), strict=True):
        assert x["arm"] == arm
        assert all(x[k] == y[k] for k in ("ms", "node", "move", "ordinary", "winner"))
        assert int(y["ready"]) > int(y["guard"]) and int(y["window"]) == 12000
        a, d = names[x["move"]], names[x["ordinary"]]
        assert a or d
        cap = cfg["arrivals"][d][1] if d else 0
        work = min(cap, max(0, 12000 - hist["boot_ms"]) * 1000 // hist["ordinary_us"])
        assert work == int(y["work"])
        if d:
            assert int(x["submitted"]) <= arrivals[d] // MS <= int(x["ms"])
        gain = base.priced_gain(ctrl, log, y, hist, cap) if a else 0
        assert gain == int(y["gain"])
        if a:
            assert a == "a" and 0 < int(x["created"]) <= int(x["ms"])
            assert records(ctrl, "price")[0]["ms"] == x["created"]
        won = names[x["winner"]]
        assert won == (arm[1].lower() if a and d else a or d)
        after = ctrl.split(f'SOP_ASYNC compare ms={x["ms"]} node={x["node"]}', 1)[
            1
        ].split("SOP_ASYNC compare ", 1)[0]
        entries = grouped(after, "decision" if won == a else "lend", x["winner"])
        if won == a:
            (offer,) = [t for t in entries if t["status"] == "OFFER"]
            assert (
                offer["node"] == x["node"]
                and offer["request"] == records(ctrl, "price")[0]["request"]
            )
            assert int(offer["elapsed_ms"]) >= int(x["ms"]) - int(x["created"])
        else:
            (loan,) = entries
            assert loan["node"] == x["node"] and loan["ms"] == x["ms"]
        choices.append(
            dict(
                s=seconds(int(x["ms"]) * MS - begin),
                ms=int(x["ms"]),
                node=x["node"],
                move=a,
                ordinary=d,
                winner=won,
                gain=gain,
                work=work,
                protected=int(y["guard"]),
            )
        )
    return choices


def comparison(d, w, arm, ref):
    opening, contest, last = w["decisions"]
    assert opening["winner"] == "b" and opening["move"] is None
    assert contest["move"] == "a" and contest["ordinary"] == "d"
    assert set((contest["winner"], last["winner"])) == {"a", "d"}
    assert not (last["move"] and last["ordinary"])
    assert contest["work"] == 80
    ctrl = (d / "controller.log").read_text()
    cut = ctrl.index(f'SOP_ASYNC compare ms={contest["ms"]} node={contest["node"]}')
    prices = records(ctrl[:cut], "price")
    checkpoints = [int(p["step"]) - int(p["redo"]) for p in prices]
    assert (
        checkpoints == sorted(checkpoints)
        and len(set(x["request"] for x in prices)) == 1
    )
    first, latest = (prices[0], prices[-1])
    first_gain = Quote.parse(first).summary()[0]
    age = contest["ms"] - int(latest["ms"])
    q = Quote.parse(latest)
    assert project(q.summary(), age) == contest["gain"]

    def fixed_prefix(cp):
        # Replay-only diagnostic. The actual transfer uses the manager's
        # selected checkpoint, checked separately below.
        counterfactual = replace(q, replay=int(latest["step"]) - cp)
        return project(counterfactual.summary(), age)

    fresh = int(latest["step"]) // 8 * 8
    gated = arm.startswith("p")
    assert get(d / "a/allocation.json")["withhold"] == gated
    assert checkpoints[0] == 72
    assert checkpoints[-1] == 72 if gated else checkpoints[-1] > 72
    assert w["optional"]["changed"]
    cp = get(d / "a/next/allocation.json")["checkpoint"]
    pre = get(d / "a/done-0.json")["step"]
    if gated:
        assert all(
            int(p["step"]) - int(p["redo"]) not in range(73, 168)
            for p in records(ctrl, "price")
        )
        assert cp == 72 if contest["winner"] == "a" else cp >= 168
    assert cp >= checkpoints[-1] and cp % 8 == 0
    written = range(8, pre + 1, 8)
    unpublished = [i for i in written if gated and 72 < i < 168]
    assert get(d / "a/saved.json") == max(i for i in written if i not in unpublished)
    assert (d / "a/unpublished.json").exists() == bool(unpublished)
    if unpublished:
        assert get(d / "a/unpublished.json") == max(unpublished)
    assert cp in written and cp not in unpublished
    receipt = []
    for rank in (0, 1):
        worker = rows(d / f"a/next/worker-{rank}.jsonl")
        restored = only(worker, "restored")
        assert restored["step"] == cp and restored["state"] == ref[cp]["state"]
        new = [x for x in worker if x["event"] == "update" and x["step"] > pre]
        assert new[0]["step"] == pre + 1
        receipt.append(new[0]["mono"])
    assert pre - cp == w["optional"]["replayed"]
    origin = get(d / "window.json")["start_ns"]
    boot = only(rows(d / "a/capacity.jsonl"), "activate")
    return dict(
        dispatch_s=contest["s"],
        first_cp=checkpoints[0],
        latest_cp=checkpoints[-1],
        first_step=int(first["step"]),
        latest_step=int(latest["step"]),
        age_ms=age,
        first_gain=first_gain,
        same_prefix_old_gain=fixed_prefix(72),
        same_prefix_fresh_gain=fixed_prefix(fresh),
        same_prefix_fresh_cp=fresh,
        gain=contest["gain"],
        work=contest["work"],
        winner=contest["winner"],
        frozen="a" if first_gain > contest["work"] else "d",
        current="a" if contest["gain"] > contest["work"] else "d",
        loaded_cp=cp,
        retired_step=pre,
        replayed=pre - cp,
        activate_s=seconds(boot["mono"] - origin),
        beyond_s=seconds(max(receipt) - origin),
    )


def dispatch_window(d, w, ref, cfg):
    # Reconstruct *completed* group updates on the original execution at
    # dispatch. Subtracting the shortened final lineage here would count
    # replay of work that was already complete when we chose a recipient.
    pre = pair(d / "a", ref)
    original = list(pre.values())
    cp = w["comparison"]["loaded_cp"]
    if w["optional"]["changed"]:
        post = pair(d / "a/next", ref)
        assert min(post) == cp + 1
        clocks = {"a": [v for k, v in pre.items() if k <= cp] + list(post.values())}
    else:
        assert cp is None and not (d / "a/next/allocation.json").exists()
        clocks = {"a": original}
    origin = get(d / "window.json")["start_ns"]
    events = rows(d / "events.jsonl")
    ctrl = (d / "controller.log").read_text()
    rules = dict(cfg, private={"h": False, "c": True}, allow=True)
    for k in ("h", "c"):
        clocks[k], _ = base.recovery(
            d / k, events, origin, rules, ctrl, spares={"v0009", "v0010"}
        )
    for k in ("b", "d"):
        clocks[k] = base.ordinary(d / k, ref)
    assert base.ledger(clocks, origin, 36) == w["steps"]
    assert all(v == sorted(v) and v[0] > origin for v in clocks.values())

    def evaluate(at):
        retained = {k: bisect_right(v, at) for k, v in clocks.items()}
        start = dict(retained, a=bisect_right(original, at))
        end = {k: bisect_right(v, at + 12 * 10**9) for k, v in clocks.items()}
        net = {k: end[k] - start[k] for k in clocks}
        assert start["a"] >= retained["a"] and start["d"] == 0
        return dict(
            start=start,
            retained_start=retained,
            end=end,
            net=net,
            pair_net=net["a"] + net["d"],
            all_net=sum(net.values()),
            all_sps=sum(net.values()) * 6 / 12,
        )

    # Check the two edges of the controller's millisecond clock.
    at = w["decisions"][1]["ms"] * MS
    result = evaluate(at)
    result["late_edge"] = evaluate(at + MS - 1)
    return result


def block(i):
    arm_order = ORDERS[i]
    p = ARCHIVE / f"round{i}"
    result = base.audited_group(p, arm_order, False, None, True)
    with TemporaryDirectory() as td:
        dst = Path(td) / "rebuilt.tgz"
        package(dst, i)
        with tarfile.open(dst) as src:
            assert (
                src.extractfile("kit.sha256").read() == (p / "kit.sha256").read_bytes()
            )
    log = (p / "control.log").read_text()
    assert "PROBE_ACCOUNTED" in log and log.count("No KFD PIDs currently running!") == 2
    assert "CPU_ONLY_STEP" in (p / "job.log").read_text()
    assert (
        (p / "accounting.txt")
        .read_text()
        .strip()
        .endswith("|cpu=12,mem=32G,node=1|0:0")
    )
    build = (result / "build-run.log").read_text().splitlines()
    assert [l for l in build if l.startswith("START ")] == ["START calibrate"] + [
        "START " + a for a in arm_order
    ]
    assert build.count("BUILD_OK") == 1 and build.count("ASYNC_COMPLETE") == 5
    ref = base.reference(0)
    hist = base.calibration(result / "calibrate", ref)
    trials = {}
    cfg = base.inputs("w0", dict(replace=3277, shrink=150))
    cfg["arrivals"] = dict(b=[400, 46], d=[1900, 80])
    for arm in arm_order:
        path = result / arm
        d = path / "w0"
        ctrl = (path / "controller.log").read_text()
        assert (d / "controller.log").read_text() in ctrl
        stream(ctrl, expected=2)
        assert (path / "limits").read_text().strip() == "2 1 adaptive"
        w = base.wave(d, arm, cfg, hist, ref, audit=allocation)
        w["comparison"] = comparison(d, w, arm, ref)
        w["dispatch_window"] = dispatch_window(d, w, ref, cfg)
        trials[arm] = w
    return dict(order=list(arm_order), calibration=hist, trials=trials)


def compact(data):
    out = io.StringIO()
    writer = None
    for key, block in data["blocks"].items():
        for arm, w in block["trials"].items():
            row = dict(
                block=key,
                arm=arm,
                **w["comparison"],
                a_dispatch=w["dispatch_window"]["start"]["a"],
                a_end_12=w["dispatch_window"]["end"]["a"],
                pair_net_12=w["dispatch_window"]["pair_net"],
                all_net_12=w["dispatch_window"]["all_net"],
                all_sps_12=w["dispatch_window"]["all_sps"],
                **{
                    f"samples_s_{n}": round(w["cumulative_steps"][n] * 6 / n, 3)
                    for n in (30, 36, 45)
                },
                **{f"steps_{k}_36": v for k, v in w["steps"].items()},
                a_finish_s=w["optional"]["finish_s"],
                b_wait_s=w["normal"]["b"]["wait_s"],
                d_wait_s=w["normal"]["d"]["wait_s"],
                h_offer_ms=w["hard"]["h"]["offer_wait_ms"],
                c_offer_ms=w["hard"]["c"]["offer_wait_ms"],
                last_update_s=w["last_update_s"],
            )
            if writer is None:
                writer = csv.DictWriter(out, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
    return out.getvalue()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Requires assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--rounds", type=int, choices=[1, 2], default=2)
    args = parser.parse_args()
    result = dict(
        window_s=36,
        samples_per_update=6,
        competitor="d",
        blocks={f"round{i}": block(i) for i in range(1, args.rounds + 1)},
    )
    for ext, contents in [
        (".json", json.dumps(result, indent=2) + "\n"),
        (".csv", compact(result)),
    ]:
        target = TARGET.with_suffix(ext)
        if args.write:
            target.write_text(contents)
        else:
            assert target.read_text() == contents
    print(compact(result))
