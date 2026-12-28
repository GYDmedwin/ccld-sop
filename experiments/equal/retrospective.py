"""Matched, retrospective single-dispatch contrasts on CCLD-Checkpoint-Live.

Every method receives the same initial quote and uses the same ranking rule.
For the optional move, vary which fields get refreshed before dispatch. Only
the two forced-order histories in each pair were executed on virtual Slurm.
"""

import argparse
import csv
from dataclasses import replace
import json
from statistics import mean

from experiments.checkpoint_live.verify import block
from experiments.information.verify import Quote, archive, native_check, project
from experiments.order_effect.verify import (
    DATA,
    H,
    JOBS,
    RAW,
    ROOT,
    SAMPLES,
    TIMES,
    decisions,
    encode,
    records,
)

OUTPUT = ROOT.parent / "outputs/CCLD-Equal/retrospective"
METHODS = ("CM", "step", "clock", "cp_id", "cp_quote", "scheduled", "frozen")
WINDOWS = ("dispatch12", *(f"start{s}" for s in TIMES))


def cp_only(first, age_ms, checkpoint):
    """First report + latest usable version ID. No later rate or step report."""
    q = Quote.parse(first)
    step = int(first["step"])
    assert step - q.replay <= checkpoint <= step + q.remaining and age_ms >= 0
    # A saved version is itself a lower bound on completed work.
    predicted = min(
        step + q.remaining, max(checkpoint, step + age_ms * 1000 // q.stay_us)
    )
    return replace(
        q, remaining=q.remaining - (predicted - step), replay=predicted - checkpoint
    )


def score(prices, at_ms):
    """Input excludes the winner and everything observed after dispatch."""
    first, last = prices[0], prices[-1]
    q0, q1 = Quote.parse(first), Quote.parse(last)
    cp0 = int(first["step"]) - q0.replay
    step = int(last["step"])
    cp1 = step - q1.replay
    sparse = first
    for row in prices:
        assert int(row["ms"]) <= at_ms
        assert row["request"] == first["request"]
        assert int(row["step"]) + int(row["left"]) == step + q1.remaining
        if int(row["step"]) - int(row["redo"]) != int(sparse["step"]) - int(
            sparse["redo"]
        ):
            sparse = row

    def age(row):
        return at_ms - int(row.get("basis_ms", row["ms"]))

    cp = cp_only(first, age(first), cp1)
    step_only = replace(q1, replay=step - cp0)
    # Optimistic scoring by configured frequency. Loading still uses actual files.
    scheduled = replace(q1, replay=step % 8)
    values = dict(
        CM=project(q1.summary(), age(last)),
        step=project(step_only.summary(), age(last)),
        clock=project(q0.summary(), age(first)),
        cp_id=cp.summary()[0],
        cp_quote=project(Quote.parse(sparse).summary(), age(sparse)),
        scheduled=project(scheduled.summary(), age(last)),
        frozen=q0.summary()[0],
    )
    return values, [q0, q1, step_only, cp, Quote.parse(sparse), scheduled]


def pick(scores, work):
    # A denotes the degraded job. Q denotes queued job d in the original trace.
    return "A" if scores > work else "Q"


def match(branches):
    """No outcome-dependent best-of-two selection."""
    assert set(branches) == {"A", "Q"}
    result = {}
    for policy in METHODS:
        winners = {pick(p[policy], p["ordinary"]) for p in branches.values()}
        result[policy] = winners.pop() if len(winners) == 1 else None
    return result


def prefix(folder, run):
    check = decisions(folder, run)
    lines = []
    for line in (folder / "controller.log").read_text().splitlines():
        lines += records(line, "price")
        if any("0" not in (e["move"], e["ordinary"]) for e in records(line, "compare")):
            break
    assert len(lines) == check["prices"]
    scores, quotes = score(lines, check["at_ms"])
    detail = run["comparison"]
    assert scores["step"] == detail["same_prefix_old_gain"]
    assert scores["scheduled"] == detail["same_prefix_fresh_gain"]
    assert scores["CM"] == check["current"] == check["recorded"]
    assert scores["cp_quote"] == check["checkpoint"]
    assert scores["clock"] == check["age_only"]
    assert scores["frozen"] == check["frozen"]
    return (
        dict(
            initial_cp=check["first_cp"],
            last_cp=check["latest_cp"],
            messages=check["prices"],
            cp_messages=check["retained"],
            step_at_quote=detail["latest_step"],
            ordinary=check["ordinary"],
            **scores,
        ),
        quotes,
    )


def metrics(trial, window):
    if window == "dispatch12":
        seconds = H // 1000
        w = trial["dispatch_window"]
        # Starting at the retained position would give free credit for replay.
        counts = {job: w["end"][job] - w["start"][job] for job in JOBS}
        assert counts == w["net"] and sum(counts.values()) == w["all_net"]
    else:
        seconds = int(window.removeprefix("start"))
        counts = {job: trial["per_job_curve"][job][seconds] for job in JOBS}
        assert sum(counts.values()) == trial["cumulative_steps"][seconds]
    total = sum(counts.values())
    return dict(
        sps=total * SAMPLES / seconds,
        updates=total,
        mover=counts["a"],
        queued=counts["d"],
        others=total - counts["a"] - counts["d"],
        mover_finish_s=trial["optional"]["finish_s"],
        queued_first_s=trial["normal"]["d"]["wait_s"],
        replay=trial["optional"]["replayed"],
    )


def summarize(rows):
    out = []
    for state in ["all", "published", "deferred"]:
        for window in WINDOWS:
            sample = [
                r
                for r in rows
                if r["window"] == window and state in ("all", r["state"])
            ]
            assert sample
            for policy in METHODS:
                cohort = [x for x in sample if x["policy"] == policy]
                keys = (
                    "sps",
                    "updates",
                    "mover",
                    "queued",
                    "others",
                    "mover_finish_s",
                    "queued_first_s",
                    "replay",
                )
                stats = {k: mean(x[k] for x in cohort) for k in keys}
                ref = [x for x in sample if x["policy"] == "CM"]
                assert [r["pair"] for r in cohort] == [r["pair"] for r in ref]
                delta = {k: mean(x[k] for x in ref) - stats[k] for k in keys}
                out.append(
                    dict(
                        state=state,
                        window=window,
                        policy=policy,
                        pairs=len(cohort),
                        mover_first=sum(x["choice"] == "A" for x in cohort),
                        **stats,
                        **{"CM_minus_" + k: v for k, v in delta.items()},
                        CM_delta_pct=100 * delta["sps"] / stats["sps"],
                    )
                )
    return out


def table(rows):
    return encode(
        [
            {k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()}
            for r in rows
        ]
    )


def evaluate(report):
    assert report["competitor"] == "d" and report["samples_per_update"] == SAMPLES == 6
    assert report["window_s"] == 36 and H == 12000
    inputs, matches, results, quotes = [], [], [], []
    for tag, b in report["blocks"].items():
        for label, state in (("f", "published"), ("p", "deferred")):
            trials, evidence = {}, {}
            pair = tag + "-" + state
            for arm, run in b["trials"].items():
                if arm[0] != label:
                    continue
                forced = "A" if arm[1] == "A" else "Q"
                assert forced not in trials
                assert run["comparison"]["winner"] == arm[1].lower()
                trials[forced] = run
                e, q = prefix(RAW / tag / "result" / arm / "w0", run)
                evidence[forced] = e
                quotes.extend(q)
                inputs.append(dict(pair=pair, forced=forced, arm=arm, **e))
            assert {p["ordinary"] for p in evidence.values()} == {80}
            choices = match(evidence)
            matches.append(dict(pair=pair, **choices))
            if None in choices.values():
                continue
            for policy, choice in choices.items():
                for window in WINDOWS:
                    results.append(
                        dict(
                            pair=pair,
                            state=state,
                            window=window,
                            policy=policy,
                            choice=choice,
                            **metrics(trials[choice], window),
                        )
                    )
    return {
        "prefixes.csv": table(inputs),
        "matches.csv": table(matches),
        "pairs.csv": table(results),
        "summary.csv": table(summarize(results)),
    }, quotes


def external_prefixes():
    """Score-only E0/ETA check. Later contests can share a wave and prefix."""
    cases, quotes = [], []
    for family, run, arm, wave, log in archive():
        prices = []
        for line in log.splitlines():
            prices.extend(records(line, "price"))
            for event in records(line, "compare"):
                if "0" in (event["move"], event["ordinary"]):
                    continue
                assert event["move"] == prices[0]["job"]
                assert int(event["window"]) == H and int(event["ready"]) > int(
                    event["guard"]
                )
                at = int(event["ms"])
                values, q = score(prices, at)
                quotes.extend(q)
                assert values["CM"] == int(event["gain"])
                cases.append(
                    dict(
                        family=family,
                        run=run,
                        arm=arm,
                        wave=wave,
                        at_ms=at,
                        ordinary=int(event["work"]),
                        **values,
                    )
                )
    with (DATA / "information.csv").open() as f:
        for case, known in zip(cases, csv.DictReader(f), strict=True):
            for k in ("family", "run", "arm", "wave", "at_ms", "ordinary"):
                assert str(case[k]) == known[k]
            assert int(known["actual_gain"]) == case["CM"]
    return cases, quotes


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = json.loads((DATA / "checkpoint-live.json").read_text())
    assert report["blocks"] == {f"round{i}": block(i) for i in (1, 2)}
    files, quotes = evaluate(report)
    cases, extra = external_prefixes()
    files["other_prefixes.csv"] = table(cases)
    print("Native projection checks", native_check(quotes + extra))
    for name, text in files.items():
        dest = OUTPUT / name
        if args.write:
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_text(text)
        else:
            assert dest.read_text() == text, name
    print(files["matches.csv"])


if __name__ == "__main__":
    main()
