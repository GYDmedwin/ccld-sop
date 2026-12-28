"""Compare realized service within each pair of matching Slurm tier assignments."""

import argparse
from collections import defaultdict
import json
from math import ceil
from pathlib import Path
from statistics import mean

from experiments.eta_stream.analysis import (
    BATCH,
    FIXED,
    FOLLOW,
    ORDINARY,
    OUT,
    RIGID,
    compare,
    encode,
    job_time,
    percentile,
    rates,
)
from experiments.priority.config import ORDERS


def contests(w):
    return [x for x in w["decisions"] if x["move"] and x["ordinary"]]


def summarize(waves):
    (policy,) = {w["comparison"]["priority"] for w in waves}
    clashes = [x for w in waves for x in contests(w)]
    strict = [x for x in clashes if x["move_tier"] != x["ordinary_tier"]]
    honored = sum(
        x["winner"]
        == (x["move"] if x["move_tier"] > x["ordinary_tier"] else x["ordinary"])
        for x in strict
    )
    assert honored == len(strict)
    assert all(
        (contests(w)[0]["move"], contests(w)[0]["ordinary"]) == ("a", "d")
        and (policy == "T" or contests(w)[0]["winner"] == policy.lower())
        for w in waves
    )
    # Include the first ordinary arrival B. Also report a common cohort E..M
    # so that changing D's class does not change the meaning of that metric.
    others = [k for k in ORDINARY if k != policy.lower()]
    waits = [w["normal"][k]["wait_s"] for w in waves for k in others]
    return dict(
        **rates(waves),
        strict_contests=len(strict),
        honored=honored,
        same_tier=len(clashes) - len(strict),
        other_normal_count=len(waits),
        other_normal_mean_s=mean(waits),
        other_normal_p95_s=percentile(waits),
        other_normal_sum_s=sum(waits),
        A_first_count=sum(contests(w)[0]["winner"] == "a" for w in waves),
        A_changed_count=sum(w["optional"]["changed"] for w in waves),
        rigid_completed=sum(len(w["hard"]) for w in waves),
        checks=sum(w["returns"] for w in waves),
    )


def service(w, k):
    info = w["priority"]["jobs"][k]
    ordinary = w["normal"].get(k, {})
    hard = w["hard"].get(k, {})
    fixed = k in FIXED
    end = job_time(w, k) if fixed else None
    return dict(
        job=k,
        partition=info["partition"],
        tier=info["tier"],
        held=info.get("held_priority"),
        steps_100=w["steps"][k],
        total_steps=w["total_steps"][k],
        completion_s=end,
        end_to_end_sps=BATCH * w["total_steps"][k] / end if fixed else None,
        arrival_s=ordinary.get("arrival_s"),
        native_s=ordinary.get("native_s"),
        first_s=ordinary.get("first_s"),
        wait_s=ordinary.get("wait_s"),
        grant_s=(
            next((x["s"] for x in w["decisions"] if x["winner"] == "a"), None)
            if k == "a"
            else ordinary.get("admitted_s", hard.get("grant_s"))
        ),
        pass_s=ordinary.get("pass_ack_s"),
        from_job=ordinary.get("source"),
        next_job=ordinary.get("next_key"),
        gap_s=hard.get("gap_s"),
        hard_offer_wait_ms=hard.get("offer_wait_ms"),
    )


def breakdown(left, right):
    """Separate differences in retained work from differences in elapsed time.

    Both components use the average of the two possible substitution orders.
    Their sum is exactly the signed difference in full-cycle rates.
    """
    a, b = left["samples"], right["samples"]
    s, t = left["drain_s"], right["drain_s"]
    assert left["fixed_jobs_samples"] == right["fixed_jobs_samples"]
    work = (b - a) * (1 / t + 1 / s) / 2
    elapsed = (b + a) * (1 / t - 1 / s) / 2
    assert abs(work + elapsed - (b / t - a / s)) < 1e-8
    return dict(
        full_delta_timed_samples=b - a,
        full_work_effect_sps=work,
        full_time_effect_sps=elapsed,
    )


def after_d(key, left, right):
    """Compare retained progress over identical wall-clock intervals after D.

    Start at the first whole second by which both D grants are recorded.
    Do not shift each curve separately or credit a cutover with its replays.
    """
    start = ceil(max(w["normal"]["d"]["admitted_s"] for w in (left, right)))
    assert start < 100
    result = []
    for mode, w in zip("IC", (left, right), strict=True):
        opening, *later = contests(w)
        d = w["normal"]["d"]
        assert opening["winner"] == "d" and opening["s"] == d["admitted_s"]
        assert all(x["s"] > opening["s"] for x in later)
        curve = w["per_job_curve"]

        def work(keys):
            return BATCH * sum(curve[k][100] - curve[k][start] for k in keys)

        fixed, timed = work(FIXED), work(RIGID)
        assert fixed + timed == BATCH * (
            w["cumulative_steps"][100] - w["cumulative_steps"][start]
        )
        e = w["normal"]["e"]
        result.append(
            dict(
                **key,
                mode=mode,
                D_grant_s=d["admitted_s"],
                D_first_s=d["first_s"],
                D_wait_s=d["wait_s"],
                D_pass_ack_s=d["pass_ack_s"],
                D_to=d["next_key"],
                next_contenders=" ".join(x["ordinary"] for x in later),
                next_winners=" ".join(x["winner"] for x in later),
                moved=w["optional"]["changed"],
                A_finish_s=job_time(w, "a"),
                E_arrival_s=e["arrival_s"],
                E_source=e["source"],
                E_grant_s=e["admitted_s"],
                E_wait_s=e["wait_s"],
                start_s=start,
                stop_s=100,
                post_D_sps=(fixed + timed) / (100 - start),
                fixed_samples=fixed,
                timed_samples=timed,
                followers_samples=work(FOLLOW),
                A_samples=work("a"),
                D_samples=work("d"),
                Z_samples=work("z"),
            )
        )
    return result


def tables(data):
    assert data["samples_per_update"] == BATCH and data["window_s"] == 100
    assert data["followers"] == list(FOLLOW)
    groups = defaultdict(list)
    pairs, jobs, dispatch, followup = [], [], [], []
    for b, block in data["blocks"].items():
        order = ORDERS[int(b.removeprefix("round"))]
        assert list(order) == block["order"] and set(order) == block["trials"].keys()
        for pair in (order[:2], order[2:]):
            i, c = sorted(pair, key=lambda arm: arm[1] == "C")
            assert i[1] == "I" and c[1] == "C" and i[0] + i[2:] == c[0] + c[2:]
            base, coord = [block["trials"][a] for a in (i, c)]
            policy = i[2]
            scene = base["comparison"]["scenario"]
            assert scene == coord["comparison"]["scenario"]
            assert base["ids"].keys() == coord["ids"].keys()
            assert all(
                base["priority"]["jobs"][k]["partition"]
                == coord["priority"]["jobs"][k]["partition"]
                for k in base["ids"]
            )
            key = dict(block=b, priority=policy, scene=scene)
            if policy == "D":
                followup.extend(after_d(key, base, coord))
            row = dict(**key, run_first=pair[0][1])
            outcomes = []
            for a, w in [(i, base), (c, coord)]:
                mode = a[1]
                assert policy == w["comparison"]["priority"]
                groups[policy, mode].append(w)
                rates_one = summarize([w])
                outcomes.append(rates_one)
                row[mode + "_contests"] = " ".join(
                    f'{x["move"]}/{x["ordinary"]}>{x["winner"]}' for x in contests(w)
                )
                row[mode + "_moved"] = w["optional"]["changed"]
                row[mode + "_D_grant_s"] = w["normal"]["d"]["admitted_s"]
                row[mode + "_E_wait_s"] = w["normal"]["e"]["wait_s"]
                for name in (
                    "A_finish_s",
                    "D_first_wait_s",
                    "D_completion_s",
                    "followers_first_mean_s",
                    "followers_first_p95_s",
                    "followers_grant_s",
                    "followers_native_s",
                    "followers_launch_s",
                    "other_normal_mean_s",
                    "hard_wait_max_s",
                    "drain_s",
                    "samples",
                    "fixed_samples_100",
                    "sps_100",
                    "full_last_sps",
                    "full_drain_sps",
                ):
                    row[mode + "_" + name] = rates_one[name]
                for k in FIXED + RIGID:
                    jobs.append(dict(**key, arm=a, mode=mode, **service(w, k)))
                for x in w["decisions"]:
                    dispatch.append(
                        dict(
                            **key,
                            arm=a,
                            mode=mode,
                            **{
                                field: x.get(field)
                                for field in (
                                    "s",
                                    "node",
                                    "ready",
                                    "protected",
                                    "move",
                                    "move_tier",
                                    "created",
                                    "ordinary",
                                    "ordinary_tier",
                                    "submitted",
                                    "gain",
                                    "work",
                                    "reason",
                                    "winner",
                                    "grant_from",
                                    "latest_cp",
                                    "eta",
                                    "cycle",
                                    "wait_a",
                                    "wait_d",
                                    "stay_ms",
                                    "move_ms",
                                    "a_first",
                                    "d_first",
                                )
                            },
                        )
                    )
            row.update(compare(base, coord))
            row.update(breakdown(*outcomes))
            for name in ("full_last_sps", "full_drain_sps", "sps_100"):
                row[name + "_pct"] = 100 * (outcomes[1][name] / outcomes[0][name] - 1)
            pairs.append(row)
    summary = [
        dict(priority=p, mode=m, **summarize(ws))
        for (p, m), ws in sorted(groups.items())
    ]
    return dict(
        pairs=pairs, summary=summary, dispatch=dispatch, jobs=jobs, after_d=followup
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertion checking")
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--write", action="store_true")
    options.add_argument("--preview", type=Path)
    args = parser.parse_args()
    data = json.loads((args.preview or OUT / "priority.json").read_text())
    if not args.preview:
        assert set(data["blocks"]) == {f"round{i}" for i in ORDERS}
    records = tables(data)
    for name, values in records.items():
        if args.preview and not values:
            continue
        path = OUT / f"priority-{name}.csv"
        if args.write:
            path.write_text(encode(values))
        elif not args.preview:
            assert path.read_text() == encode(values), path
    for row in records["pairs"]:
        print(
            row["priority"],
            row["scene"],
            row["I_contests"],
            "->",
            row["C_contests"],
            "followers Δs",
            round(row["delta_followers_first_mean_s"], 3),
            "100s Δ%",
            round(row["sps_100_pct"], 2),
            "drain Δ%",
            round(row["full_drain_sps_pct"], 2),
        )
