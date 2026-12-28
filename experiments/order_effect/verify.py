"""Separate measured branch contrasts from prefix-matched scheduling rules."""

import argparse
import csv
import io
import json
from statistics import mean

from experiments.revision.verify import compare, ROOT, records, H
from experiments.e0.verify import BATCH as SAMPLES, JOBS

TIMES = (30, 36, 45)
RULES = ("frozen", "age_only", "checkpoint", "current")
DATA = ROOT / "results"
RAW = ROOT.parent / "outputs/CCLD-Checkpoint-Live"


def policy(price, key):
    # The same tie rule as the shared controller.
    return "A" if price[key] > price["ordinary"] else "D"


def decisions(folder, trial):
    log = (folder / "controller.log").read_text()
    # Decisions use pre-dispatch data only, independent of forced order.
    observations, _ = compare(log)
    (p,) = observations
    (event,) = [
        r for r in records(log, "compare") if "0" not in (r["move"], r["ordinary"])
    ]
    assert p["recorded"] == p["current"] and int(event["ms"]) == p["at_ms"]
    assert event["move"] == str(trial["ids"]["a"]) and event["ordinary"] == str(
        trial["ids"]["d"]
    )
    selected = "A" if event["winner"] == event["move"] else "D"
    assert event["winner"] in (event["move"], event["ordinary"])
    assert trial["steps"] == {k: trial["per_job_curve"][k][36] for k in JOBS}
    for s in TIMES:
        assert trial["cumulative_steps"][s] == sum(
            trial["per_job_curve"][k][s] for k in JOBS
        )
    return dict(p, selected=selected)


def measured(trial, t):
    row = dict(
        steps=trial["cumulative_steps"][t],
        d_wait_s=trial["normal"]["d"]["wait_s"],
        both_wait_s=mean(trial["normal"][k]["wait_s"] for k in "bd"),
        last_s=trial["last_update_s"],
        drain_s=trial["drained_s"],
        max_hard_ms=max(trial["hard"][k]["offer_wait_ms"] for k in "hc"),
    )
    row.update({k: trial["per_job_curve"][k][t] for k in JOBS})
    return row


def aggregate(trials, t):
    items = [measured(x, t) for x in trials]
    assert items
    return dict(
        n=len(items),
        steps=sum(x["steps"] for x in items),
        samples_s=round(SAMPLES * mean(x["steps"] for x in items) / t, 4),
        mean_D_wait_s=round(mean(x["d_wait_s"] for x in items), 4),
        mean_ordinary_wait_s=round(mean(x["both_wait_s"] for x in items), 4),
        mean_last_s=round(mean(x["last_s"] for x in items), 4),
        mean_drain_s=round(mean(x["drain_s"] for x in items), 4),
        max_hard_ms=max(x["max_hard_ms"] for x in items),
    )


def match(price):
    assert set(price) == {"A", "D"}
    choices = {"A_first": "A", "D_first": "D"}
    for key in RULES:
        candidates = {policy(p, key) for p in price.values()}
        choices[key] = candidates.pop() if len(candidates) == 1 else None
    return choices


def local_window(runs, price):
    # Comparison on the controller horizon is a secondary diagnostic.
    # The live position at dispatch includes any work later discarded.
    out = {}
    for k in ("A", "D"):
        w = runs[k]["dispatch_window"]
        assert all(w["net"][j] == w["end"][j] - w["start"][j] for j in JOBS)
        assert w["pair_net"] == w["net"]["a"] + w["net"]["d"]
        assert w["all_net"] == sum(w["net"][j] for j in JOBS)
        assert w["start"]["d"] == 0 and w["start"]["a"] >= w["retained_start"]["a"]
        p = price[k]
        out.update(
            {
                k + "_first_" + key: v
                for key, v in dict(
                    frozen_margin=p["frozen"] - p["ordinary"],
                    time_margin=p["age_only"] - p["ordinary"],
                    revised_margin=p["current"] - p["ordinary"],
                    step=w["start"]["a"],
                    AD_net=w["pair_net"],
                    cluster_net=w["all_net"],
                    AD_end=w["end"]["a"] + w["end"]["d"],
                    cluster_end=sum(w["end"].values()),
                ).items()
            }
        )
    for key in ("AD_net", "cluster_net", "AD_end", "cluster_end"):
        out["delta_" + key] = out["A_first_" + key] - out["D_first_" + key]
    return out


def evaluate(report, raw=RAW):
    assert (
        report["samples_per_update"] == SAMPLES
        and report["competitor"] == "d"
        and report["window_s"] == 36
    )
    assert H == 12000
    windows = []
    rows = []
    pairs = []
    for block, obj in report["blocks"].items():
        grouped = {}
        for name, trial in obj["trials"].items():
            p = decisions(raw / block / "result" / name / "w0", trial)
            assert name[1] == p["selected"] and name[0] in "fp"
            condition = "published" if name[0] == "f" else "deferred"
            assert p["selected"] not in grouped.setdefault(condition, {})
            grouped[condition][p["selected"]] = (trial, p)
        assert len(grouped) == 2
        for condition, values in grouped.items():
            runs = {k: values[k][0] for k in "AD"}
            price = {k: values[k][1] for k in "AD"}
            assert len({p["ordinary"] for p in price.values()}) == 1
            picks = match(price)
            windows.append(
                dict(block=block, state=condition, **local_window(runs, price))
            )
            pairs.append((block, condition, runs, picks))
            for t in TIMES:
                a, d = [measured(runs[k], t) for k in "AD"]
                delta = a["steps"] - d["steps"]
                parts = [a[k] - d[k] for k in JOBS]
                assert sum(parts) == delta
                rows.append(
                    dict(
                        block=block,
                        state=condition,
                        cutoff_s=t,
                        A_first_steps=a["steps"],
                        D_first_steps=d["steps"],
                        delta_steps=delta,
                        delta_A=parts[0],
                        delta_D=parts[-1],
                        delta_others=sum(parts[1:-1]),
                        A_first_D_wait_s=a["d_wait_s"],
                        D_first_D_wait_s=d["d_wait_s"],
                        A_first_last_s=a["last_s"],
                        D_first_last_s=d["last_s"],
                        **{k: picks[k] or "unmatched" for k in RULES},
                    )
                )
    assert pairs
    results = []
    for scope in ("published", "deferred", "all"):
        pool = [
            (runs, picks)
            for _, cond, runs, picks in pairs
            if cond == scope or scope == "all"
        ]
        matched = [(runs, picks) for runs, picks in pool if all(picks.values())]
        if not matched:
            continue
        for t in TIMES:
            for method in ("A_first", "D_first", *RULES):
                cohort = [runs[picks[method]] for runs, picks in matched]
                res = aggregate(cohort, t)
                results.append(
                    dict(
                        state=scope,
                        cutoff_s=t,
                        rule=method,
                        total_pairs=len(pool),
                        A_first=sum(picks[method] == "A" for _, picks in matched),
                        net_AD_12s=sum(
                            w["dispatch_window"]["pair_net"] for w in cohort
                        ),
                        net_cluster_12s=sum(
                            w["dispatch_window"]["all_net"] for w in cohort
                        ),
                        **res,
                    )
                )
    return rows, results, windows


def encode(rows):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = json.loads((DATA / "checkpoint-live.json").read_text())
    for tag, table in zip(
        ("pairs", "policies", "windows"), evaluate(report), strict=True
    ):
        path = DATA / f"order-{tag}.csv"
        if args.write:
            path.write_text(encode(table))
        else:
            assert path.read_bytes() == encode(table).encode(), path
        print(encode([r for r in table if r.get("cutoff_s", 36) == 36]))
