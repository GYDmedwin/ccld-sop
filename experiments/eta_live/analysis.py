"""Paired online policy effects and controlled receiver sensitivity, kept separate."""

import argparse
import csv
from io import StringIO
import json
from pathlib import Path
from statistics import mean
from subprocess import check_output
from tempfile import TemporaryDirectory

from experiments.e0.verify import JOBS, BATCH, WINDOW, records
from experiments.eta_live.verify import ARCHIVE, TARGET
from experiments.information.verify import Quote, project
from tools.controller_fixture import compile_controller


def single_contest(w):
    opening, clash, *rest = w["decisions"]
    assert opening["winner"] == "b"
    assert (clash["move"], clash["ordinary"]) == ("a", "d")
    if w["optional"]["changed"]:
        (last,) = rest
        assert {clash["winner"], last["winner"]} == {"a", "d"}
        return clash, last
    assert not rest and clash["winner"] == "d" and "withdrawn_s" in w["optional"]
    return clash, None


def scope(name, block):
    if block in ("round3", "round4"):
        return "long_review" if name.startswith("l") else "review"
    return "prompt" if name.startswith("f") else "deferred"


def timeline(folder, name, block, w, hist, native):
    c, last = single_contest(w)
    at = c["ms"]
    log = (folder / "controller.log").read_text()
    before, _ = log.split(f'SOP_ASYNC orders ms={at} node={c["node"]} ')
    prices = records(before, "price")
    p = prices[-1]
    measured = w["comparison"]
    wait = measured["predicted_second_ms"]
    pair_time = measured["predicted_pair_ms"]
    second_ms = measured["actual_second_ms"]
    pair_ms = measured["actual_pair_ms"]
    assert wait and pair_time
    if last:
        assert pair_ms > second_ms > 0
    else:
        assert second_ms is None and measured["loaded_cp"] is None
    cap = w["total_steps"]["d"]
    assert cap in (80, 108)
    # Re-evaluate every prefix in the real compiled scheduling function.
    # An alternative ETA is an assumed eligible common inspection only.
    # Its physical progress and all execution outcomes remain unobserved.
    static = tuple(int(p[x]) for x in ("left", "redo", "fast_us", "stay_us", "pause"))
    elapsed = at - int(p["basis_ms"])
    life = int(prices[0]["ms"]) + 60000 - at
    assert 0 <= elapsed and life > 0

    def sample(eta):
        return (
            *static,
            elapsed,
            hist["ordinary_us"],
            hist["boot_ms"],
            cap,
            c["cycle"],
            eta,
            life,
            0,
        )

    def dispatch(mode, delays):
        data = "".join(" ".join(map(str, sample(delta))) + "\n" for delta in delays)
        outcomes = (
            check_output([native, str(mode)], input=data, text=True)
            .strip()
            .splitlines()
        )
        assert len(outcomes) == len(delays)
        return outcomes

    actual = c["eta"]
    (baseline,) = dispatch(0, [actual])
    (legacy,) = dispatch(1, [actual])
    current, none, short, long = dispatch(2, [actual, 0, 3000, 14000])
    assert baseline.lower() == c["baseline"] and current.lower() == c["predicted"]
    assert (baseline if name[1] == "F" else current).lower() == c["winner"]
    # The estimate allows a delayed move. A later unopposed bid in the
    # current controller still needs positive 12 s gain. Isolate that
    # assumption with the same prefix, without assuming a new checkpoint.
    later = project(Quote.parse(p).summary(), elapsed + c["wait_a"])
    strict_time = (
        c["d_first"]
        if later and c["wait_a"] < life
        else max(c["ordinary_ms"], c["stay_ms"])
    )
    strict_pick = baseline
    if c["a_first"] != strict_time:
        strict_pick = (
            "A" if c["move_ms"] < c["stay_ms"] and c["a_first"] < strict_time else "D"
        )
    return dict(
        block=block,
        arm=name,
        scene=scope(name, block),
        policy=name[1],
        actual=c["winner"].upper(),
        t=c["s"],
        checkpoint_at_choice=int(p["step"]) - int(p["redo"]),
        loaded=measured["loaded_cp"],
        source=c["source"],
        cycle_ms=c["cycle"],
        incoming_ms=actual or "",
        incoming_pass_ms=measured["actual_pass_ms"],
        next_assigned=last["node"] if last else None,
        observed_ready_ms=measured["second_stock_ms"],
        protected_ms=measured["second_guard_wait_ms"],
        wait_if_A_first=c["wait_d"],
        wait_if_D_first=c["wait_a"],
        observed_wait_ms=second_ms,
        wait_error_ms=second_ms - wait if last else None,
        predicted_A_first_ms=c["a_first"],
        predicted_D_first_ms=c["d_first"],
        observed_pair_ms=pair_ms,
        pair_error_ms=round(pair_ms - pair_time, 3),
        fixed=baseline,
        legacy_eta12=legacy,
        completion=current,
        without_incoming=none,
        hypothetical_3s=short,
        hypothetical_14s=long,
        frozen_late_gain=later,
        frozen_eligible_D_first_ms=strict_time,
        frozen_eligible_pick=strict_pick,
        actual_next_cp=measured["next_cp"],
        actual_next_gain=measured["next_gain"],
    )


def compare_all(data, native):
    timings = []
    pairs = []
    trials = {}
    for block, obj in data["blocks"].items():
        for name, w in obj["trials"].items():
            folder = ARCHIVE / block / "result" / name / "w0"
            row = timeline(folder, name, block, w, obj["calibration"], native)
            timings.append(row)
            key = block, row["scene"]
            assert name[1] not in trials.setdefault(key, {})
            trials[key][name[1]] = w
    for (block, state), trial in trials.items():
        f, e = trial["F"], trial["E"]
        fc, ec = single_contest(f)[0], single_contest(e)[0]
        for cutoff in (30, WINDOW, 45):
            extra = {
                k: e["per_job_curve"][k][cutoff] - f["per_job_curve"][k][cutoff]
                for k in JOBS
            }
            first, second = f["cumulative_steps"][cutoff], e["cumulative_steps"][cutoff]
            assert sum(extra.values()) == second - first
            pairs.append(
                dict(
                    block=block,
                    scene=state,
                    cutoff_s=cutoff,
                    F_first=fc["winner"].upper(),
                    E_first=ec["winner"].upper(),
                    F_steps=first,
                    E_steps=second,
                    delta_steps=second - first,
                    delta_A=extra["a"],
                    delta_D=extra["d"],
                    delta_other=sum(extra[k] for k in "hcb"),
                    delta_D_wait_s=round(
                        e["normal"]["d"]["wait_s"] - f["normal"]["d"]["wait_s"], 4
                    ),
                )
            )
    summary = []
    for state in ("prompt", "deferred", "primary", "review", "long_review"):
        subset = [
            p
            for (_, key), p in trials.items()
            if (key in ("prompt", "deferred") if state == "primary" else state == key)
        ]
        if not subset:
            continue

        def stats(arm):
            runs = [p[arm] for p in subset]
            # These windows have policy-dependent lengths. Sum work and
            # time separately so that short waves do not get extra weight.
            samples = BATCH * sum(sum(w["total_steps"].values()) for w in runs)
            assert all(
                w["last_update_s"] <= w["drained_s"]
                and w["cumulative_steps"][-1] == sum(w["total_steps"].values())
                for w in runs
            )
            return dict(
                n=len(runs),
                **{
                    f"samples_s_{s}": round(
                        BATCH * mean(w["cumulative_steps"][s] for w in runs) / s, 5
                    )
                    for s in (30, 36, 45)
                },
                D_wait_s=round(mean(w["normal"]["d"]["wait_s"] for w in runs), 5),
                pair_finish_s=round(
                    mean(
                        max(w["normal"]["d"]["finish_s"], w["optional"]["finish_s"])
                        for w in runs
                    ),
                    5,
                ),
                last_s=round(mean(w["last_update_s"] for w in runs), 5),
                drained_s=round(mean(w["drained_s"] for w in runs), 5),
                total_samples=samples,
                through_last_sps=round(
                    samples / sum(w["last_update_s"] for w in runs), 5
                ),
                through_drain_sps=round(samples / sum(w["drained_s"] for w in runs), 5),
                hard_max_ms=max(
                    w["hard"][k]["offer_wait_ms"] for w in runs for k in "hc"
                ),
                pair_steps_12s=sum(w["dispatch_window"]["pair_net"] for w in runs),
                all_steps_12s=sum(w["dispatch_window"]["all_net"] for w in runs),
            )

        for arm in "FE":
            summary.append(dict(scene=state, policy=arm, **stats(arm)))
    return timings, pairs, summary


def encode(rows):
    buf = StringIO()
    out = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    return buf.getvalue()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    cli = argparse.ArgumentParser()
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--preview", action="store_true")
    args = cli.parse_args()
    data = json.loads(TARGET.with_suffix(".json").read_text())
    if not args.preview:
        assert set(data["blocks"]) == {f"round{i}" for i in range(1, 5)}
    with TemporaryDirectory() as temp:
        tables = compare_all(data, compile_controller(Path(temp), "eta_live"))
    for name, rows in zip(("orders", "pairs", "summary"), tables, strict=True):
        path = TARGET.with_name(f"eta-live-{name}.csv")
        value = encode(rows)
        if args.preview:
            print(value)
        elif args.write:
            path.write_text(value)
        else:
            assert path.read_text() == value, path
    if not args.preview:
        print(encode(tables[-1]))
