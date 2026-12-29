"""Compare two Job-authorized replay paths, paired by batch and trial suffix.

Keep controlled (one extra real observation tick) and natural arrivals separate.
Clipped phase timings overlap by design. Only a sample on the dispatch thread
can directly block authorization. All latency differences use one host's clock.
"""

import argparse
from collections import defaultdict
import json
from math import isclose
from pathlib import Path
import re
from statistics import median

from adapters.runtime_events import rdma_key
from experiments.hybrid_grant.audit import paired
from experiments.job_gate import flight_score
from experiments.job_gate.flight_score import END, FAULT
from experiments.one_side.verify import lines, load, one, rate

TRIAL = re.compile(r"(serial|urgent)([1-9][0-9]*)")
MODES = ("serial", "urgent")
SECTIONS = ("tick", "collect", "relay", "events", "evaluate", "publish", "record", "sample")


def dispatch(trace, mode, request, approved, command, wc):
    """Reconcile the receiver's request with the listener, policy and probe clocks."""
    phases = defaultdict(list)
    for x in trace:
        assert 0 < x["begin"] <= x["end"] and x["cpu"] >= 0
        phases[x["phase"]].append(x)
    (listen,) = phases["listen"]
    main = listen["thread"]
    assert listen["mode"] == mode and type(listen["observe_first"]) is bool
    ready, accept, read = (listen[k] for k in ("ready", "accept", "read"))
    entry, decided = command["received_ns"], command["decided_ns"]
    assert request <= ready == listen["begin"] <= accept <= read <= entry <= decided <= approved
    # sendall may return to Python after the peer has already read the grant.
    assert decided <= listen["end"]
    stamps = [request, ready, accept, read, entry, decided, approved]
    labels = (
        "request_to_ready",
        "ready_to_accept",
        "accept_to_read",
        "read_to_planner",
        "planner_to_decided",
        "reply",
    )
    metrics = {name + "_ms": (b - a) / 1e6 for name, a, b in zip(labels, stamps, stamps[1:])}
    metrics["request_to_planner_ms"] = (entry - request) / 1e6
    metrics["listener_cpu_ms"] = listen["cpu"] / 1e6

    samples = phases["sample"]
    assert samples and phases["record"]
    (owner,) = {x["thread"] for x in samples + phases["record"]}
    assert (owner == main) == (mode == "serial")
    assert all(x["thread"] == main for x in trace if x["phase"] not in ("record", "sample"))
    for name in SECTIONS:
        spans = sorted(phases[name], key=lambda x: x["begin"])
        assert spans and all(a["end"] <= b["begin"] for a, b in zip(spans, spans[1:]))
        metrics[name + "_overlap_ms"] = (
            sum(max(0, min(t["end"], entry) - max(t["begin"], request)) for t in spans) / 1e6
        )
    metrics["main_sample_overlap_ms"] = metrics["sample_overlap_ms"] if owner == main else 0.0
    metrics["sample_cpu_ms"] = sum(t["cpu"] for t in samples) / 1e6
    metrics["sample_ms"] = sum(t["end"] - t["begin"] for t in samples) / 1e6

    # The work completion and repaired frame may consume two different probes,
    # or share a cached reading. Attribute a delay only to the matching incident.
    report = command["report"]
    assert wc["event"] == "wc_error" and wc["id"] == report["cid"]
    assert wc["rank"] == report["dst"] and wc["peer"] == report["src"]
    assert wc["code"] == report["status"] and wc["qp"] > 0
    assert all(wc[k] == report[k] for k in ("instance", "pid"))
    local = {t["observed_ns"]: t for t in samples}
    assert len(local) == len(samples)

    def merged(key):
        attached = [t for t in phases["attach"] if t["key"] == key and t["observed_ns"] in local]
        assert attached, f"missing local hardware evidence for {key}"
        first = min(attached, key=lambda t: t["begin"])
        sample = local[first["observed_ns"]]
        assert first["begin"] >= sample["end"]
        return first, sample, len(attached)

    rdma, sample, fault_count = merged(list(rdma_key(wc)))
    assert sample["observed_ns"] >= wc["observed_ns"]
    frame, later, frame_count = merged(["transport", report["cid"], report["seq"]])
    metrics["sample_to_merge_ms"] = (frame["end"] - later["end"]) / 1e6
    metrics["request_to_merge_ms"] = (frame["end"] - request) / 1e6
    metrics["rdma_sample_to_merge_ms"] = (rdma["end"] - sample["end"]) / 1e6
    metrics["request_to_rdma_merge_ms"] = (rdma["end"] - request) / 1e6
    metrics["rdma_sample_ms"] = (sample["end"] - sample["begin"]) / 1e6
    metrics["rdma_sample_cpu_ms"] = sample["cpu"] / 1e6
    metrics["rdma_overlap_ms"] = (
        max(0, min(sample["end"], entry) - max(sample["begin"], request)) / 1e6
    )

    ticks = phases["tick"]
    active = [t for t in ticks if 0 < t["common"] < END]
    valid = [t for t in active if t["valid"]]
    assert valid, "no valid live step coverage"
    after_first = [t for t in active if t["begin"] >= valid[0]["begin"]]
    metrics["max_tick_ms"] = max(t["end"] - t["begin"] for t in active) / 1e6
    metrics["valid_live_ticks_pct"] = 100 * len(valid) / len(active)
    metrics["valid_after_first_pct"] = 100 * len(valid) / len(after_first)
    details = dict(
        observe_first=listen["observe_first"],
        tick_before_accept=any(ready <= t["begin"] <= t["end"] <= accept for t in ticks),
        sample_before_planner=sample["begin"] < entry,
        sample_at_request=sample["begin"] <= request < sample["end"],
        sample_on_main=owner == main,
        sample_count=len(samples),
        record_count=len(phases["record"]),
        attached=frame_count,
        rdma_attached=fault_count,
        rdma_merged_before_planner=rdma["end"] <= entry,
        shared_sample=sample is later,
        live_ticks=len(active),
        valid_ticks=len(valid),
        invalid_after_first=len(after_first) - len(valid),
        first_valid_common=valid[0]["common"],
        last_valid_common=valid[-1]["common"],
    )
    return metrics, details


def grade(values):
    return (
        "degraded" if min(values) >= 0.10 else ("stable" if max(values) < 0.10 else "inconclusive")
    )


def performance(status, workers, dp):
    """Independently reconstruct each complete window and its final two-window verdict."""
    base, windows = status["reference"], status["windows"]
    assert [(w["first"], w["last"]) for w in [base, *windows]] == [
        (17, 40),
        (42, 57),
        (58, 73),
        (74, 89),
    ]
    for w in [base, *windows]:
        start, end = w["first"], w["last"]
        step = 512e3 / rate(workers, start - 1, end)
        assert isclose(w["step_ms"], step)
        if w is not base:
            assert isclose(w["step_loss"], 1 - base["step_ms"] / step, abs_tol=1e-10)
        for group, ops in dp.items():
            duration = median(ops[i] for i in range(start, end + 1))
            assert isclose(w["dp_ms"][group], duration)
            if w is not base:
                assert isclose(
                    w["dp_loss"][group], 1 - base["dp_ms"][group] / duration, abs_tol=1e-10
                )
    recent = windows[-2:]
    assert status["training"] == grade([w["step_loss"] for w in recent])
    assert status["communication"] == {
        group: grade([w["dp_loss"][group] for w in recent]) for group in dp
    }


def heartbeats(path, workers):
    peer = path.parents[1] / "node-1" / path.name
    counts = []
    for rank, rows in workers.items():
        name = one(rows, "layout")["instance"] + ".jsonl"
        start, end = lines(path / "events" / name)
        file = Path("observations") / name
        beats = lines(path / file)
        if rank >= 8:
            assert beats == lines(peer / file)
        assert beats
        counts.append(len(beats))
        stamp, step = start["observed_ns"], 0
        for beat in beats:
            assert beat["kind"] == "step_observation" and beat["source"] == "steps"
            assert all(beat[k] == start[k] for k in ("rank", "instance", "pid", "attempt", "epoch"))
            assert stamp < beat["observed_ns"] <= end["observed_ns"]
            assert step <= beat["iteration"] <= END
            stamp, step = beat["observed_ns"], beat["iteration"]
    return counts


def progress(history):
    """Measure consecutive increases of the common step, ignoring startup and teardown."""
    points = []
    for row in history:
        current = row.get("common") or 0
        if current and (not points or current != points[-1][0]):
            points.append((current, row["wall_ns"]))
    assert points[0][0] < FAULT and points[-1][0] == END
    gaps = []
    for (a, start), (b, end) in zip(points, points[1:]):
        assert a < b and start <= end
        gaps.append(((end - start) / 1e6, a, b))
    (fault,) = [gap for gap in gaps if gap[1] < FAULT <= gap[2]]
    worst, left, right = max(gaps)
    return dict(
        history_max_gap_ms=worst,
        history_median_gap_ms=median(x[0] for x in gaps),
        history_fault_gap_ms=fault[0],
    ), dict(
        progress_updates=len(points),
        max_gap_steps=max(b - a for _, a, b in gaps),
        max_gap_interval=[left, right],
    )


def observations(path):
    workers = {i: lines(path / f"worker-{i}.jsonl") for i in range(16)}
    dp, _ = paired(path, workers, 1, END)
    beats = heartbeats(path, workers)
    status = load(path / "cm-status.json")
    steps, coverage = status["step_evidence"], status["step_observation"]
    assert steps["common_iteration"] == steps["common_update"] == END
    assert steps["consumed_samples"] == END * 4 and steps["issue"] is None
    # All workers exit normally. A stale last heartbeat at teardown is expected.
    assert coverage["reported_ranks"] == 16 and not coverage["writer_failed"]
    assert not coverage["watermark_mismatch"] and not coverage["log_ahead"]
    history = lines(path / "cm-history.jsonl")
    metrics, details = progress(history)
    measured = [x for x in history if x.get("performance") == "observed"]
    latest = measured[-1]
    assert latest["common"] == END and latest["transport"] == "frames_repaired"
    assert all(latest[k] == v for k, v in status["transport_health"].items())
    performance(latest, workers, dp)
    impacts = lines(path / "job-impact.jsonl")
    for i, impact in enumerate(impacts, 1):
        assert impact["revision"] == i
        if impact["performance"] != "pending":
            assert any(
                row["common"] == impact["common"] and row["training"] == impact["performance"]
                for row in measured
            )
    metrics["warmed_tps"] = rate(workers, 16, END)
    details.update(
        step_receipts=16 * END,
        collective_receipts=2 * sum(len(g) for g in dp.values()),
        common=steps["common_update"],
        heartbeats=sum(beats),
        heartbeat_ranks=len(beats),
        min_heartbeats=min(beats),
        first_measured_common=measured[0]["common"],
        training=latest["training"],
        affected_dp=latest["communication"]["0-8"],
        impact_revisions=len(impacts),
        impact_performance=impacts[-1]["performance"],
    )
    return metrics, details


def trial(path, *, pattern=TRIAL, inspect=dispatch):
    mode = pattern.fullmatch(path.name)[1]
    row = flight_score.trial(path, mode="job")
    row["mode"] = mode
    receiver = lines(path / "transport-0.jsonl")
    (command,) = lines(path / "reroute.jsonl")
    latency, row["dispatch"] = inspect(
        lines(path / "dispatch.jsonl"),
        mode,
        one(receiver, "job_request")["mono"],
        one(receiver, "job_approved")["mono"],
        command,
        one(lines(path / "rdma-0.jsonl"), "wc_error"),
    )
    observation, row["observation"] = observations(path)
    row["metrics"].update(latency, **observation)
    return row


def score(folders, *, pattern=TRIAL, modes=MODES, check=None):
    result = flight_score.score(folders, pattern=pattern, check=check or trial, modes=modes)
    runs = result["trials"]
    assert len(result["matched"].get("deltas", [])) * 2 == len(runs), "unpaired trial"
    (controlled,) = {x["dispatch"]["observe_first"] for x in runs}
    result["arrival"] = "controlled" if controlled else "natural"
    result["contrast"] = f"{modes[1]} - {modes[0]}, matched within each batch"
    by_name = {(r["batch"], r["trial"]): r["metrics"] for r in runs}
    for metric in ("valid_live_ticks", "valid_after_first", "post_loss"):
        key = metric + "_pp"
        for d in result["matched"]["deltas"]:
            a, b = (by_name[d["batch"], mode + d["pair"]] for mode in modes)
            d[key] = b[metric + "_pct"] - a[metric + "_pct"]
        result["matched"]["median"][key] = median(d[key] for d in result["matched"]["deltas"])
    for mode in modes:
        arm = [x for x in runs if x["mode"] == mode]
        result.setdefault("counts", {})[mode] = dict(
            trials=len(arm),
            tick_before_accept=sum(x["dispatch"]["tick_before_accept"] for x in arm),
            sample_before_planner=sum(x["dispatch"]["sample_before_planner"] for x in arm),
            overlapping_sample=sum(x["metrics"]["sample_overlap_ms"] > 0 for x in arm),
            blocking_sample=sum(x["metrics"]["main_sample_overlap_ms"] > 0 for x in arm),
        )
    return result


def compare(folders, *, check=None):
    groups = defaultdict(list)
    for folder in folders:
        (controlled,) = {
            event["observe_first"]
            for f in (folder / "result/node-0").glob("*/dispatch.jsonl")
            for event in lines(f)
            if event["phase"] == "listen"
        }
        groups[controlled].append(folder)
    results = [(check or score)(group) for group in groups.values()]
    if len(results) == 1:
        return results[0]
    return {r["arrival"]: r for r in results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--separate", action="store_true", help="score each batch independently")
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    out = [score([p]) for p in args.folders] if args.separate else compare(args.folders)
    print(json.dumps(out, indent=2, allow_nan=False))
