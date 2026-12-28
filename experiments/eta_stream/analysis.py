"""Reduce matched live traces, preserving individual waits and their origin."""

import argparse
import csv
from io import StringIO
import json
from math import ceil
from pathlib import Path
from statistics import mean, median

from experiments.eta_stream.config import FOLLOW, ORDERS

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results"
BATCH = 6
SCENES = {"p": "checkpoint", "l": "inspection"}
ORDINARY = ("b", "d", *FOLLOW)
FIXED = ("a", *ORDINARY)
RIGID = ("h", "c", "z")
CUTS = (36, 50, 65, 80, 90, 100)


def percentile(values, q=0.95):
    return sorted(values)[ceil(q * len(values)) - 1]


def encode(rows):
    rows = list(rows)
    b = StringIO()
    out = csv.DictWriter(b, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    for r in rows:
        assert r.keys() == rows[0].keys()
        out.writerow(
            {k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()}
        )
    return b.getvalue()


def job_time(w, job):
    if job == "a":
        return w["optional"]["finish_s"]
    r = w["normal"][job]
    return r["finish_s"] - r["arrival_s"]


def rates(ws):
    """Sum work and elapsed time separately across the finite runs."""
    samples = BATCH * sum(sum(w["total_steps"].values()) for w in ws)
    result = dict(
        trials=len(ws),
        samples=samples,
        full_last_sps=samples / sum(w["last_update_s"] for w in ws),
        full_drain_sps=samples / sum(w["drained_s"] for w in ws),
        last_s=mean(w["last_update_s"] for w in ws),
        drain_s=mean(w["drained_s"] for w in ws),
        fixed_jobs_samples=BATCH * sum(w["total_steps"][j] for w in ws for j in FIXED),
        time_limited_samples=BATCH
        * sum(w["total_steps"][j] for w in ws for j in RIGID),
    )
    for t in CUTS:
        result[f"sps_{t}"] = mean(w["cumulative_steps"][t] for w in ws) * BATCH / t
    result["sps_30_to_100"] = (
        BATCH
        * mean(w["cumulative_steps"][100] - w["cumulative_steps"][30] for w in ws)
        / 70
    )
    result.update(
        pair_last_s=mean(
            max(w["optional"]["finish_s"], w["normal"]["d"]["finish_s"]) for w in ws
        ),
        fixed_samples_100=BATCH * sum(w["steps"][k] for w in ws for k in FIXED),
        fixed_mean_completion_s=mean(job_time(w, k) for w in ws for k in FIXED),
        A_finish_s=mean(job_time(w, "a") for w in ws),
        D_completion_s=mean(job_time(w, "d") for w in ws),
        D_first_wait_s=mean(w["normal"]["d"]["wait_s"] for w in ws),
        hard_wait_max_s=max(w["hard"][k]["offer_wait_ms"] for w in ws for k in RIGID)
        / 1000,
        Z_offer_wait_s=mean(w["hard"]["z"]["offer_wait_ms"] for w in ws) / 1000,
        Z_update_gap_s=mean(w["hard"]["z"]["gap_s"] for w in ws),
        Z_steps=mean(w["total_steps"]["z"] for w in ws),
    )
    for name, jobs in [("followers", FOLLOW), ("ordinary", ORDINARY)]:
        items = [w["normal"][k] for w in ws for k in jobs]
        waits = [r["wait_s"] for r in items]
        grant = [r["admitted_s"] - r["arrival_s"] for r in items]
        native = [r["native_s"] - r["admitted_s"] for r in items]
        launch = [r["first_s"] - r["native_s"] for r in items]
        assert abs(mean(waits) - mean(grant) - mean(native) - mean(launch)) <= 0.002
        m = dict(
            n=len(items),
            grant_s=mean(grant),
            native_s=mean(native),
            launch_s=mean(launch),
            first_mean_s=mean(waits),
            first_median_s=median(waits),
            first_p95_s=percentile(waits),
            first_max_s=max(waits),
            wait_sum_s=sum(waits),
            jct_mean_s=mean(r["finish_s"] - r["arrival_s"] for r in items),
            queued_100=sum(r["admitted_s"] > 100 for r in items),
            no_first_100=sum(not r["started_by_window"] for r in items),
            unfinished_100=sum(not r["finished_by_window"] for r in items),
        )
        result.update({f"{name}_{k}": v for k, v in m.items()})
    return result


def tradeoff(fixed, eta):
    """Post-hoc service preferences on the same executions, never a dispatcher."""
    assert len(fixed) == len(eta) > 0
    diff = {
        k: mean(
            job_time(e, k) - job_time(f, k) for f, e in zip(fixed, eta, strict=True)
        )
        for k in FIXED
    }
    a = diff["a"]
    ordinary = sum(diff[k] for k in ORDINARY)
    return dict(
        pairs=len(fixed),
        A_delta_s=a,
        D_delta_s=diff["d"],
        ordinary_total_delta_s=ordinary,
        equal_total_delta_s=a + ordinary,
        by_width_total_delta_node_s=2 * a + ordinary,
        A_relative_weight_at_tie=-ordinary / a if a * ordinary < 0 else None,
        improved=sum(
            job_time(e, k) < job_time(f, k)
            for f, e in zip(fixed, eta, strict=True)
            for k in FIXED
        ),
        delayed=sum(
            job_time(e, k) > job_time(f, k)
            for f, e in zip(fixed, eta, strict=True)
            for k in FIXED
        ),
    )


def compare(f, e):
    assert set(f["total_steps"]) == set(e["total_steps"]) == set(FIXED + RIGID)
    for w in (f, e):
        assert w["cumulative_steps"][-1] == sum(w["total_steps"].values())
        assert w["last_update_s"] <= w["drained_s"]
        assert w["cumulative_steps"][100] == sum(w["steps"].values())
    for job in FIXED:
        assert f["total_steps"][job] == e["total_steps"][job]
    result = {}
    fixed, eta = rates([f]), rates([e])
    for metric in (
        "pair_last_s",
        "full_last_sps",
        "full_drain_sps",
        "sps_100",
        "followers_first_mean_s",
        "ordinary_first_mean_s",
        "D_first_wait_s",
        "Z_offer_wait_s",
        "Z_update_gap_s",
        "A_finish_s",
        "D_completion_s",
        "fixed_mean_completion_s",
        "last_s",
        "drain_s",
    ):
        result["delta_" + metric] = eta[metric] - fixed[metric]
    for name, jobs in [
        ("A", "a"),
        ("D", "d"),
        ("B", "b"),
        ("follow", FOLLOW),
        ("HC", "hc"),
        ("Z", "z"),
    ]:
        result["delta_steps_" + name] = sum(e["steps"][j] - f["steps"][j] for j in jobs)
    delta = sum(v for k, v in result.items() if k.startswith("delta_steps_"))
    assert delta == e["cumulative_steps"][100] - f["cumulative_steps"][100]
    result["delta_steps_all"] = delta
    for name, jobs in [("followers", FOLLOW), ("ordinary", ORDINARY)]:
        waits = [e["normal"][j]["wait_s"] - f["normal"][j]["wait_s"] for j in jobs]
        result.update(
            {
                name + "_shorter": sum(v < 0 for v in waits),
                name + "_longer": sum(v > 0 for v in waits),
                name + "_delta_sum_s": sum(waits),
            }
        )
    return result


def tables(data):
    dispatch, waits, turns, pairs, jobs = [], [], [], [], []
    paths = []
    pool = {scene: {mode: [] for mode in "FE"} for scene in [*SCENES.values(), "all"]}
    for b, block in data["blocks"].items():
        idx = int(b.removeprefix("round"))
        assert set(block["trials"]) == set(ORDERS[idx])
        for code, scene in SCENES.items():
            arms = [f"{code}{p}{idx}" for p in "FE"]
            f, e = [block["trials"][a] for a in arms]
            pairs.append(dict(block=b, scene=scene, **compare(f, e)))
            for name in (*FIXED, *RIGID):
                row = dict(
                    block=b,
                    scene=scene,
                    job=name,
                    cohort="rigid" if name in RIGID else "fixed",
                )
                for mode, w in zip("FE", (f, e), strict=True):
                    total = w["total_steps"][name]
                    target_time = job_time(w, name) if name in FIXED else None
                    row.update(
                        {
                            mode + "_steps100": w["steps"][name],
                            mode + "_total": total,
                            mode
                            + "_fraction100": (
                                w["steps"][name] / total if target_time else None
                            ),
                            mode + "_completion_s": target_time,
                            mode
                            + "_end_to_end_sps": (
                                BATCH * total / target_time if target_time else None
                            ),
                            mode
                            + "_gap_s": (
                                w["hard"][name]["gap_s"] if name in RIGID else None
                            ),
                            mode
                            + "_offer_wait_s": (
                                w["hard"][name]["offer_wait_ms"] / 1000
                                if name in RIGID
                                else None
                            ),
                        }
                    )
                jobs.append(row)
            for arm, w in zip(arms, (f, e), strict=True):
                mode = arm[1]
                pool[scene][mode].append(w)
                pool["all"][mode].append(w)
                key = dict(block=b, scene=scene, arm=arm, policy=mode)
                z = w["hard"]["z"]
                normal = w["normal"]
                old = [c for c in w["cycles"] if c["owner"] == "a_old"]
                assert len(old) == int(w["optional"]["changed"])
                paths.append(
                    dict(
                        **key,
                        first=w["comparison"]["winner"],
                        clash_s=w["comparison"]["dispatch_s"],
                        A_old_check_s=old[0]["check_s"] if old else None,
                        A_old_pass_ack_s=old[0]["pass_ack_s"] if old else None,
                        A_old_to=old[0]["next_key"] if old else None,
                        D_grant_s=normal["d"]["admitted_s"],
                        D_pass_ack_s=normal["d"]["pass_ack_s"],
                        D_to=normal["d"]["next_key"],
                        F_grant_s=normal["f"]["admitted_s"],
                        F_pass_ack_s=normal["f"]["pass_ack_s"],
                        F_to=normal["f"]["next_key"],
                        Z_arrival_s=z["arrival_s"],
                        Z_registered_s=z["registered_s"],
                        Z_guard_seen_s=z["guard_seen_s"],
                        Z_granted_from=z["source"],
                        Z_grant_s=z["grant_s"],
                        Z_guard_off_s=z["guard_off_s"],
                        Z_refill_s=z["refill_s"],
                        I_from=normal["i"]["source"],
                        I_arrival_s=normal["i"]["arrival_s"],
                        I_grant_s=normal["i"]["admitted_s"],
                        I_first_s=normal["i"]["first_s"],
                        I_grant_minus_Z_reg_s=normal["i"]["admitted_s"]
                        - z["registered_s"],
                        M_first_s=normal["m"]["first_s"],
                        drained_s=w["drained_s"],
                    )
                )
                for k in ORDINARY:
                    q = w["normal"][k]
                    waits.append(
                        dict(
                            **key,
                            job=k,
                            following=int(k in FOLLOW),
                            node=q["node"],
                            source=q["source"],
                            source_pass_ack_s=q["source_pass_ack_s"],
                            arrival_s=q["arrival_s"],
                            grant_s=q["admitted_s"],
                            native_s=q["native_s"],
                            first_s=q["first_s"],
                            last_s=q["finish_s"],
                            to_grant_s=q["admitted_s"] - q["arrival_s"],
                            to_first_s=q["wait_s"],
                            to_last_s=q["finish_s"] - q["arrival_s"],
                            check_s=q["check_s"],
                            test_s=q["test_s"],
                            pass_ack_s=q["pass_ack_s"],
                            next_key=q["next_key"],
                            next_grant_s=q["next_grant_s"],
                        )
                    )
                for event in w["decisions"]:
                    if not (event["ordinary"] and event["move"]):
                        continue
                    dispatch.append(
                        dict(
                            **key,
                            **{
                                k: event.get(k)
                                for k in (
                                    "s",
                                    "node",
                                    "move",
                                    "ordinary",
                                    "latest_cp",
                                    "gain",
                                    "work",
                                    "eta",
                                    "cycle",
                                    "wait_d",
                                    "wait_a",
                                    "a_first",
                                    "d_first",
                                    "baseline",
                                    "predicted",
                                    "winner",
                                )
                            },
                        )
                    )
                for c in w["cycles"]:
                    turns.append(dict(**key, **c))
    summary = [
        dict(scene=scene, policy=p, **rates(group))
        for scene, arms in pool.items()
        for p, group in arms.items()
    ]
    return dict(
        summary=summary,
        tradeoffs=[
            dict(scene=scene, **tradeoff(arms["F"], arms["E"]))
            for scene, arms in pool.items()
        ],
        pairs=pairs,
        waits=waits,
        jobs=jobs,
        turns=turns,
        dispatch=dispatch,
        paths=paths,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--preview",
        type=Path,
        help="Preview a partial verified JSON file without writing results",
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertion checking")
    data = json.loads((args.preview or OUT / "eta-stream.json").read_text())
    if not args.preview:
        assert set(data["blocks"]) == {"round1", "round2"}
    records = tables(data)
    for name, rows in records.items():
        dst = OUT / f"eta-stream-{name}.csv"
        text = encode(rows)
        if args.preview:
            continue
        if args.write:
            dst.write_text(text)
        else:
            assert dst.read_text() == text, dst
    print(encode(records["summary"]))
    print(encode(records["pairs"]))
