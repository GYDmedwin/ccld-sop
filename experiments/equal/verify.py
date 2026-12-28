"""Independently reconstruct grants, common progress and useful work.
Run from the repository root. No Slurm access or accelerator required.
"""

import argparse
from bisect import bisect_right
import csv
import json
from pathlib import Path
from statistics import mean
from experiments.q32.verify import (
    get,
    rows,
    only,
    find,
    optional,
    calibration,
    ordinary,
    reference,
    target,
    ROOT,
)
from experiments.q3_joint.verify import records
from experiments.role.verify import verify_run
from experiments.equal.config import SCENES, inputs, lane
from experiments.equal.trigger import publish
from experiments.equal.rate import due, reprice
from experiments.equal.strong import lane as rate_lane
from ccld_sop.opportunity import Work

BASE = ROOT.parent / "outputs/CCLD-Equal"
NS = 10**9


def audit_training(d, ref, hist):
    cfg = get(d / "provision.json")
    expected = inputs(d.name.replace("-R-", "-D-"))
    if "-R-" in d.name:
        expected["policy"] = "R"
    assert cfg == expected
    a, b = d / "a", d / "b"
    init = get(a / "allocation.json")
    assert (init["delay_ms"], init["later_ms"], init["withhold"]) == (
        112,
        cfg["later_ms"],
        cfg["withhold"],
    )
    assert init["updates"] == cfg["updates"]
    log, ac, plan = optional(a, ref, hist)
    bc = ordinary(b, ref)
    assert len(ac) == 288 and len(bc) == 100
    first = get(d / "window.json")["start_ns"]
    events = rows(d / "events.jsonl")
    initial, final = find(events, "snapshot")
    assert initial["jobs"]["a"]["NodeList"] == "v[0001-0002]"
    assert all(
        n[:2] == ["IDLE", "gpu:0"] and n[2] in (None, "SOP2/NORMAL/0", "SOP2/READY/0")
        for n in final["nodes"].values()
    )
    assert all(row["JobState"] == "COMPLETED" for row in final["jobs"].values())
    arrival = target(events, "arrival", "b")["mono"]
    b_start = target(events, "ordinary_start", "b")
    assert first < arrival < b_start["mono"] < bc[0]
    ctl = (d / "controller.log").read_text()
    aid, bid = init["job"], get(b / "demand.json")["job"]
    (lend,) = records(ctl, "lend")
    assert lend["job"] == bid and b_start["receipt"]["NodeList"] == lend["node"]
    assert "unverified_return" not in ctl
    for x in find(events, "check"):
        assert x["native"] == "IDLE" and x["gres"] == "gpu:0"
        matching = [
            t
            for t in find(events, "test")
            if t["generation"] == x["generation"]
            and t["node"] == x["node"]
            and t["mono"] > x["mono"]
        ]
        assert len(matching) == 1 and matching[0]["result"] == "PASS"
    if plan["changed"]:
        assert any(x["node"] == "v0002" for x in find(events, "check"))
        cp = only(log, "activate")["plan"]["checkpoint"]
        assert cp % 8 == 0 and not (cfg["withhold"] and 72 < cp < 168)
        assert sum(x["status"] == "VERIFIED" for x in records(ctl, "decision")) == 1
    else:
        cp = None
    switch = only(rows(a / "transport-1.jsonl"), "reconnected")
    price = records(ctl, "price")
    assert price
    sent = [r for r in log if r["event"] in ("move", "refresh")]
    assert all(int(x["step"]) > 40 for x in price)
    # A price accepted immediately before an offer can still be in flight
    # on its way back to the client. Use the controller clock at dispatch.
    for x in price:
        key = (x["request"], int(x["step"]), int(x["redo"]), int(x["stay_us"]))
        assert any(
            (
                m["request"]["request_id"],
                m["work"]["update"],
                m["work"]["replay"],
                m["work"]["stay_us"],
            )
            == key
            for m in sent
        )
    last = initial = None
    if cfg["policy"] == "R":
        streams = {
            i: {x["step"]: x for x in find(rows(a / f"worker-{i}.jsonl"), "update")}
            for i in (0, 1)
        }
        assert not find(log, "script_skip")
    for m in log:
        if m["event"] in ("move", "cancel"):
            last = None
        if m["event"] not in ("move", "refresh", "unsent"):
            continue
        w = m["work"]
        saved = w["update"] - w["replay"]
        assert w["remaining"] + w["update"] == 288 and saved % 8 == 0
        assert not (cfg["withhold"] and 72 < saved < 168)
        key = (w["update"], saved)
        if cfg["policy"] == "R":
            assert due(last, *key)
            assert m["event"] in ("move", "refresh")
            if m["event"] == "move":
                initial = Work(**w)
            else:
                assert last is not None and reprice(initial, *key, streams) == Work(**w)
                assert all(
                    streams[i][w["update"]]["mono"] <= m["mono"] for i in streams
                )
        if cfg["policy"] in ("I", "E"):
            assert publish(cfg["policy"], last, key) == (m["event"] != "unsent")
        if m["event"] != "unsent":
            last = key
    # The first PASS makes v0003 eligible. No order is imposed by the driver.
    comp = next(x for x in records(ctl, "compare") if x["node"] == "v0003")
    at = int(comp["ms"])
    assert comp["ordinary"] == bid and comp["winner"] in (aid, bid)
    winner = "mover" if comp["winner"] == aid else "queued"
    assert (lend["node"] == "v0003") == (winner == "queued")
    assert at * 10**6 > switch["mono"]
    elapsed = (at * 10**6 - first) / NS
    before = [x for x in price if int(x["ms"]) <= at]
    quote = before[-1]
    assert int(quote["step"]) - int(quote["redo"]) <= int(quote["step"])
    order = next((x for x in records(ctl, "orders") if int(x["ms"]) == at), {})
    if order:
        assert order["mode"] == "2" and order["chosen"] == comp["winner"]
    t = lambda x: round((x - first) / NS, 6)
    pair_finish = max(ac[-1], bc[-1])
    out = dict(
        case=d.name,
        scene=cfg["scene"],
        policy=cfg["policy"],
        block=cfg["block"],
        first=winner,
        moved=int(plan["changed"]),
        order_checked=int(bool(order)),
        dispatch_s=round(elapsed, 6),
        quote_step=int(quote["step"]),
        priced_cp=int(quote["step"]) - int(quote["redo"]),
        priced_ms=int(quote["stay_us"]) / 1000,
        old_cost_s=round((at - int(quote["ms"])) / 1000, 4),
        reports=len(before),
        requests=len(find(log, "move")),
        withdrawals=len(find(log, "cancel")),
        withdrawn_at="|".join(str(x["common"]) for x in find(log, "cancel")),
        requested_at="|".join(str(x["common"]) for x in find(log, "move")),
        refreshes=len(find(log, "refresh")),
        script_skips=len(find(log, "script_skip")),
        first_cp=int(price[0]["step"]) - int(price[0]["redo"]),
        next_ms=order.get("eta"),
        move_ms=order.get("move_ms"),
        stay_ms=order.get("stay_ms"),
        first_a_ms=order.get("a_first"),
        first_b_ms=order.get("d_first"),
        loaded=cp,
        redo=plan.get("replayed", 0),
        arrival_s=t(arrival),
        wait_s=round((bc[0] - arrival) / NS, 6),
        mover_s=t(ac[-1]),
        ordinary_s=t(bc[-1]),
        both_s=t(pair_finish),
        drain_sps=round(6 * 388 * NS / (pair_finish - first), 6),
    )
    for cutoff in (24, 30, 36, 45):
        a_n, b_n = (bisect_right(v, first + cutoff * NS) for v in (ac, bc))
        out.update(
            {
                f"a{cutoff}": a_n,
                f"b{cutoff}": b_n,
                f"sps{cutoff}": round(6 * (a_n + b_n) / cutoff, 6),
            }
        )
    return out


METRICS = (
    "reports",
    "withdrawals",
    "refreshes",
    "priced_ms",
    "old_cost_s",
    "redo",
    "mover_s",
    "wait_s",
    "ordinary_s",
    "both_s",
    "sps24",
    "sps30",
    "sps36",
    "sps45",
    "drain_sps",
)


def summarize(trials, strong=False):
    summaries = []
    contrasts = []
    for scenario in (*SCENES, "all"):
        group = [t for t in trials if scenario == "all" or t["scene"] == scenario]
        policies = {}
        for policy in "RD" if strong else "IED":
            runs = [t for t in group if t["policy"] == policy]
            assert len(runs) == (8 if scenario == "all" else 2)
            by_key = {(t["scene"], t["block"]): t for t in runs}
            assert len(by_key) == len(runs)
            policies[policy] = by_key
            summaries.append(
                dict(
                    scene=scenario,
                    policy=policy,
                    n=len(runs),
                    mover_first=sum(t["first"] == "mover" for t in runs),
                    moves=sum(t["moved"] for t in runs),
                    **{
                        metric: round(mean(t[metric] for t in runs), 6)
                        for metric in METRICS
                    },
                )
            )
        for base in ("R",) if strong else ("E", "I"):
            d, b = policies["D"], policies[base]
            assert d.keys() == b.keys()

            def delta(metric):
                return round(mean(d[k][metric] - b[k][metric] for k in d), 6)

            contrasts.append(
                dict(
                    scene=scenario,
                    against=base,
                    n=len(d),
                    order_changes=sum(b[k]["first"] != d[k]["first"] for k in d),
                    **{"delta_" + metric: delta(metric) for metric in METRICS},
                    **{
                        "pct_"
                        + metric: round(
                            100
                            * (
                                sum(t[metric] for t in d.values())
                                / sum(t[metric] for t in b.values())
                                - 1
                            ),
                            6,
                        )
                        for metric in ("sps36", "both_s", "drain_sps")
                    },
                )
            )
    return summaries, contrasts


def check(folder):
    strong = folder.name == "strong"
    manifest = verify_run(folder)
    for rel, src in (
        ("equal_trigger.py", "trigger.py"),
        ("cluster/config.py", "config.py"),
    ) + ((("rate_script.py", "rate.py"),) if strong else ()):
        import hashlib

        content = Path(__file__).with_name(src).read_bytes()
        if strong and src == "config.py":
            content = content.replace(b'policy in "IED"', b'policy in "DR"')
        assert manifest[rel] == hashlib.sha256(content).hexdigest()
    path = folder / "result"
    names = [n for i in range(4) for n in (rate_lane if strong else lane)(i)]
    build = (path / "build-run.log").read_text().splitlines()
    for tag in ("START", "END"):
        assert sorted(x.split()[1] for x in build if x.startswith(tag + " ")) == sorted(
            ["calibrate"] + names
        )
    ref = reference(0, steps=288)
    hist = calibration(path / "calibrate", ref)
    trials = [audit_training(path / case, ref, hist) for case in sorted(names)]
    return trials


def main(write, strong=False):
    import io

    trials = check(BASE / ("strong" if strong else "live"))
    tables = (trials, *summarize(trials, strong))
    for name, table in zip(("trials", "summary", "paired"), tables):
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
        target_file = BASE / (("strong-" if strong else "") + name + ".csv")
        if write:
            target_file.write_text(out.getvalue())
        assert target_file.read_text() == out.getvalue()
    print(
        f"Verified {len(trials)} live allocations, {len(trials)*388} retained updates."
    )
    for x in tables[-1]:
        if x["against"] in ("E", "R"):
            print(x["scene"], x["order_changes"], x["delta_both_s"], x["pct_sps36"])


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--write", action="store_true")
    options.add_argument("--strong", action="store_true")
    args = options.parse_args()
    main(args.write, args.strong)
