"""Audit optional-move revisions and match *one* decision to complete E0 waves."""

import argparse
import csv
import io
import json
from statistics import mean

from experiments.e0.verify import OUT, ROOT, ORDER, WAVES, experiment, records
from experiments.information.verify import H, Quote, archive, native_check, project

OUTDIR = ROOT / "results/revision"
RULES = ("arrival", "frozen", "age_only", "checkpoint", "current", "ordinary_cut")
TIMES = (30, 36, 40, 45)


def compare(log):
    """Filter prices online. Equal timestamps follow the controller's log order."""
    full, sparse, observations = [], [], []
    for line in log.splitlines():
        for event in records(line, "price"):
            quote = Quote.parse(event)
            step, ms = int(event["step"]), int(event["ms"])
            cp = step - quote.replay
            basis = int(event.get("basis_ms", ms))
            if full:
                assert event["job"] == job and event["request"] == request
                assert ms >= received and step + quote.remaining == total
                if step == prev:
                    assert cp > full[-1][1] and basis == full[-1][0]
                else:
                    assert step > prev and basis == ms
            else:
                assert basis == ms
                job, request, total = (
                    event["job"],
                    event["request"],
                    step + quote.remaining,
                )
            prev, received = step, ms
            full.append((basis, cp, quote))
            if not sparse or cp != sparse[-1][1]:
                sparse.append(full[-1])
        for c in records(line, "compare"):
            if "0" in (c["move"], c["ordinary"]):
                continue
            now, ordinary = int(c["ms"]), int(c["work"])
            assert c["move"] == job and int(c["window"]) == H
            assert int(c["ready"]) > int(c["guard"])

            assert now >= received

            def age(x):
                return project(x[2].summary(), now - x[0])

            observations.append(
                dict(
                    at_ms=now,
                    first_ms=full[0][0],
                    prices=len(full),
                    retained=len(sparse),
                    first_cp=full[0][1],
                    latest_cp=full[-1][1],
                    ordinary=ordinary,
                    frozen=full[0][2].summary()[0],
                    age_only=age(full[0]),
                    checkpoint=age(sparse[-1]),
                    current=age(full[-1]),
                    recorded=int(c["gain"]),
                )
            )
    return observations, [q for _, _, q in full]


def audit():
    records_out, quotes, prefixes = [], [], []
    for family, run, arm, i, log in archive():
        contests, q = compare(log)
        assert contests
        for c in contests:
            assert c["current"] == c["recorded"]
            records_out.append(dict(family=family, run=run, arm=arm, wave=i, **c))
        # Only count distinct prices through the last contest. A wave with two
        # decisions has a shared prefix. Do not count that prefix twice.
        prefixes.append(contests[-1])
        quotes.extend(q[: contests[-1]["prices"]])
    expected = list(
        csv.DictReader((ROOT / "results/information.csv").read_text().splitlines())
    )
    for row, old in zip(records_out, expected, strict=True):
        for k, new in (
            ("at_ms", "at_ms"),
            ("first_static", "frozen"),
            ("first_aged", "age_only"),
            ("actual_gain", "current"),
            ("ordinary", "ordinary"),
        ):
            assert int(old[k]) == row[new]
        assert all(str(row[k]) == old[k] for k in ("family", "run", "arm", "wave"))
    assert len(quotes) == sum(c["prices"] for c in prefixes)

    def error(k):
        return dict(
            changed_scores=sum(c[k] != c["current"] for c in records_out),
            max_abs_error=max(abs(c[k] - c["current"]) for c in records_out),
            changed_winners=sum(
                (c[k] > c["ordinary"]) != (c["current"] > c["ordinary"])
                for c in records_out
            ),
        )

    lo = max(c["ordinary"] for c in records_out if c["current"] > c["ordinary"])
    hi = min(c["ordinary"] for c in records_out if c["current"] <= c["ordinary"])
    assert all(
        (c["current"] > c["ordinary"]) == (c["ordinary"] <= lo) for c in records_out
    )
    return records_out, dict(
        waves=len(prefixes),
        contests=len(records_out),
        full_prices=len(quotes),
        native_projection_checks=native_check(quotes),
        checkpoint_prices=sum(c["retained"] for c in prefixes),
        errors={k: error(k) for k in ("frozen", "age_only", "checkpoint")},
        post_hoc_threshold_min=lo,
        post_hoc_threshold_max=hi - 1,
    )


def paired_waves(verified):
    # Each wave has one contested allocation. The other two decisions are
    # uncontested. This is a retrospective single-decision replacement.
    for run in ORDER:
        for i, spec in enumerate(WAVES):
            pair = []
            for arm in ("local", "joint"):
                wave = verified["blocks"][run]["arms"][arm]["waves"][i]
                assert wave["name"] == spec["name"] and wave["target_at_b"] == 1
                raw = (
                    OUT / run / "result" / arm / f"w{i}" / "controller.log"
                ).read_text()
                (obs,) = compare(raw)[0]
                (branch,) = [
                    c
                    for c in records(raw, "e0")
                    if "0" not in (c["ordinary"], c["move"])
                ]
                first, r, last = wave["decisions"]
                assert (first["winner"], r["move"], r["ordinary"]) == ("b", "a", "d")
                assert {r["winner"], last["winner"]} == {"a", "d"}
                assert not (last["ordinary"] and last["move"])
                assert obs["at_ms"] == int(branch["ms"]) and obs["first_ms"] == int(
                    branch["created"]
                )
                assert (
                    obs["current"] == r["reconstructed_gain"]
                    and obs["ordinary"] == r["work"]
                )
                submit = int(branch["submitted"])
                obs.update(
                    submitted_ms=submit,
                    waited_ms=obs["at_ms"] - submit,
                    arrival="a" if obs["first_ms"] < submit else "d",
                    arm=arm,
                    recorded_order=r["winner"],
                    run=run,
                    scene=wave["name"],
                )
                expected = (
                    obs["arrival"]
                    if arm == "local"
                    else ("a" if obs["current"] > obs["ordinary"] else "d")
                )
                assert r["winner"] == expected
                pair.append((obs, wave))
            assert {x["recorded_order"] for x, _ in pair} == {"a", "d"}
            yield pair


def choose(row, rule, guard_ms, cut):
    if guard_ms is not None and row["waited_ms"] >= guard_ms:
        return "d"
    if rule == "arrival":
        return row["arrival"]
    if rule == "ordinary_cut":
        return "a" if row["ordinary"] <= cut else "d"
    return "a" if row[rule] > row["ordinary"] else "d"


def match(pairs, rule, guard_ms, cut):
    selected = []
    sequence = []
    for pair in pairs:
        picks = {choose(x, rule, guard_ms, cut) for x, _ in pair}
        if len(picks) != 1:
            sequence.append("?")
            continue
        (winner,) = picks
        sequence.append(winner.upper())
        (whole,) = [w for x, w in pair if x["recorded_order"] == winner]
        selected.append(whole)
    result = dict(
        rule=rule,
        guard_ms=guard_ms,
        choices="".join(sequence),
        matched=len(selected),
        unmatched=len(pairs) - len(selected),
    )
    if len(selected) != len(pairs):
        return result
    waits = [w["normal"][job]["wait_s"] for w in selected for job in "bd"]
    hard = [w["hard"][job]["offer_wait_ms"] for w in selected for job in "hc"]
    result.update(
        ordinary_mean_s=round(mean(waits), 4),
        ordinary_max_s=max(waits),
        d_mean_s=round(mean(w["normal"]["d"]["wait_s"] for w in selected), 4),
        hard_over_5s=sum(x > 5000 for x in hard),
        hard_max_ms=max(hard),
        **{f"steps_{k}": sum(w["steps"][k] for w in selected) for k in "ahcbd"},
        **{
            f"samples_s_{t}": round(
                6
                * sum(w["cumulative_steps"][t] for w in selected)
                / (t * len(selected)),
                4,
            )
            for t in TIMES
        },
    )
    return result


def csv_text(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def run():
    comparisons, audit_info = audit()
    verified = experiment(OUT, False)
    assert verified == json.loads((ROOT / "results/e0.json").read_text())
    pairs = list(paired_waves(verified))
    assert len(pairs) == 6
    cut = audit_info["post_hoc_threshold_min"]
    assert cut <= audit_info["post_hoc_threshold_max"]
    # Include every exact transition, both integer edges and no guard.
    ages = {r["waited_ms"] for pair in pairs for r, _ in pair}
    guards = [None, *sorted({0, H, 3 * H // 2, 2 * H, *ages, *(x + 1 for x in ages)})]
    matched = [match(pairs, rule, g, cut) for g in guards for rule in RULES]
    for rule, arm in (("arrival", "local"), ("current", "joint")):
        (row,) = [m for m in matched if m["guard_ms"] is None and m["rule"] == rule]
        assert row["unmatched"] == 0
        assert all(
            x["recorded_order"].upper() == letter
            for pair, letter in zip(pairs, row["choices"], strict=True)
            for x, _ in pair
            if x["arm"] == arm
        )
    summary = dict(
        audit=audit_info,
        eligible_pairs=len(pairs),
        wait_thresholds_ms=guards,
        selected=[m for m in matched if m["guard_ms"] in (None, H, 3 * H // 2, 2 * H)],
    )
    return {
        "summary.json": json.dumps(summary, indent=2) + "\n",
        "matched.csv": csv_text(matched),
        "prefixes.csv": csv_text(comparisons),
        "pairs.csv": csv_text([x for pair in pairs for x, _ in pair]),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    outputs = run()
    for name, contents in outputs.items():
        path = OUTDIR / name
        if args.write:
            OUTDIR.mkdir(exist_ok=True)
            path.write_text(contents)
        else:
            assert path.read_text() == contents, name
    print(json.loads(outputs["summary.json"])["audit"])
    print(*outputs["matched.csv"].splitlines()[:7], sep="\n")
