"""Validate live per-node recording and separate two-host sensor counterfactuals."""

import argparse
from collections import Counter
import json
import logging
import tarfile
from pathlib import Path
from statistics import median

from .replay import lines, read, play
from .sensor_fixture import SENSOR_ARMS
from .verify import equivalent
from tools.replay_cm import OUTPUT, ROOT


def cost(rows, phase, duration):
    values = [r for r in rows if r["phase"] == phase]
    if not values:
        return dict(count=0, cpu_ns=0)
    cpu = sum(v["cpu_ns"] for v in values)
    return dict(
        count=len(values),
        cpu_ns=cpu,
        percent_of_one_thread=round(100 * cpu / duration, 4),
        median_cpu_ms=round(median(v["cpu_ns"] for v in values) / 1e6, 4),
        median_elapsed_ms=round(median(v["elapsed_ns"] for v in values) / 1e6, 4),
        max_elapsed_ms=round(max(v["elapsed_ns"] for v in values) / 1e6, 4),
    )


def live(src):
    rows = lines(src / "batches.jsonl")
    receipt = read(src / "receipt.json")
    assert receipt["caught_up"] and receipt["collector"] == 0 and receipt["state"] == "finished"
    layouts = [lines(src / f"worker-{r}.jsonl")[0] for r in range(8)]
    assert all(
        set(row["groups"]) == {"tp", "dp", "pp"}
        and all(len(members) == 2 and r in members for members in row["groups"].values())
        for r, row in enumerate(layouts)
    )
    devices = [row["gpu_pci"] for row in layouts]
    assert len(set(devices)) == 8 and all(devices)
    equivalent(rows, list(play(src)), sensor_change=True)
    times = lines(src / "device-cost.jsonl")
    assert times[0]["phase"] == "start" and times[-1]["phase"] == "end"
    duration = times[-1]["time_ns"] - times[0]["time_ns"]
    assert duration > 0 and times[0]["interval_s"] == 1
    assert all(1 <= r["retained"] <= 3 for r in times[1:-1])
    record = cost(times, "record", duration)
    analysis = cost(times, "analysis", duration)
    assert record["count"] > 0
    checked = [r for r in rows if r["checked"] is not None]
    events = [e for r in rows for e in r["events"]]
    assert len(checked) == analysis["count"]
    channels = (
        set.intersection(*(set(row["checked"][pci]) for row in checked for pci in devices))
        if checked
        else set()
    )
    result = dict(
        source=src.name,
        gpu_count=len(devices),
        duration_ns=duration,
        raw_channels=times[0]["channels"],
        record=record,
        analysis=analysis,
        batches=len(rows),
        common_gpu_channels=sorted(channels),
        event_counts=dict(sorted(Counter(e["symptom"] for e in events).items())),
        hardware_evidence=dict(
            sorted(Counter(h["kind"] for e in events for h in e["hardware"]).items())
        ),
        final_common=rows[-1]["common_update"],
        final_assessment=rows[-1]["assessment"],
        final_decision=rows[-1]["decision"],
    )
    kind = src.name.split("-")[0]
    if kind != "crash":
        assert receipt["codes"] == [0] * 8 and receipt["watch"] == 0
        assert rows[-1]["decision"] == ["CONTINUE", "progress_confirmed"]
    if kind == "control":
        return result
    assert {
        "temp1_crit",
        "temp2_crit",
        "temp3_crit",
        "power1_cap",
        "Hotspot",
        "HBM",
        "VRHot",
        "PPT",
        "pci",
    } <= channels
    # Private injection markers are read only once the actual job decisions have been replayed.
    marks = [m for p in src.glob("worker-*.jsonl") for m in lines(p) if m["event"] == "inject"]
    assert marks and all(m["action"] == kind for m in marks)
    (rank,) = {m["rank"] for m in marks}
    axis = marks[0]["axis"].upper()
    symptoms = {"slow": ("entry_skew", "slow"), "hang": ("wait",), "crash": ("process_exit",)}[kind]
    matches = [
        e
        for e in events
        if e["ranks"] == [rank]
        and e["symptom"] in symptoms
        and (kind == "crash" or e["domain"] == axis)
    ]
    assert matches
    if kind == "crash":
        assert receipt["codes"][rank] == 137 and matches[0]["exit_code"] == -9
    result["event"] = next(
        (e for e in matches if e["step"] in {m["step"] for m in marks}), matches[0]
    )
    frame = next(b for b in rows if result["event"] in b["events"])
    result["job_at_receipt"] = dict(assessment=frame["assessment"], decision=frame["decision"])
    return result


def peers(path):
    cases = {
        c["source"]: c for c in read(ROOT / "results/runtime-events.json")["cases"] if "live" in c
    }
    expected = dict(read_only=None, **SENSOR_ARMS)
    rows = lines(path)
    assert len(rows) == len(cases) * len(expected)
    results = {}
    for source, case in cases.items():
        group = {r["arm"]: r for r in rows if r["source"] == source}
        assert set(group) == set(expected)
        for arm, row in group.items():
            original = row["original"]
            assert row["reader"] != row["job"]
            assert original == dict(case["live"], event_id=original["event_id"])
            assert row["replies"] > 0 and row["replies"] == row["requests"] + int(
                original["symptom"] == "process_exit"
            )
            assert [row["action"], row["reason"]] == case["job_at_receipt"]["decision"]
            if not expected[arm]:
                assert not row["updates"]
                continue
            (after,) = row["updates"]
            (h,) = after["hardware"]
            assert after == dict(original, version=original["version"] + 1, hardware=[h])
            assert set(h) == {"host", "device", "kind", "since_ns", "observed_ns"}
            assert h["host"] == row["reader"] and h["kind"] == expected[arm]
            assert h["device"] == case["replay_only"]["matching_gpu"][0]["device"]
            if arm in ("thermal", "ppt"):
                assert 0 < h["since_ns"] < h["observed_ns"]
            else:
                assert h["since_ns"] is None
            if arm == "prior_hot":
                assert h["observed_ns"] < row["first_sample_ns"]
        results[source] = dict(
            first=group["prior_hot"]["original"],
            prior_hot=group["prior_hot"]["updates"][0],
            first_sample_ns=group["prior_hot"]["first_sample_ns"],
            decision=case["job_at_receipt"]["decision"],
            updates_by_arm={arm: len(row["updates"]) for arm, row in group.items()},
        )
    return dict(
        rows=len(rows),
        expected=expected,
        cases=results,
        revised=sum(bool(r["updates"]) for r in rows),
        unchanged=sum(not r["updates"] for r in rows),
    )


def resource_usage(live_trials):
    duration = sum(c["duration_ns"] for c in live_trials)
    return {
        p: dict(
            count=sum(c[p]["count"] for c in live_trials),
            thread_cpu_percent=round(100 * sum(c[p]["cpu_ns"] for c in live_trials) / duration, 4),
        )
        for p in ("record", "analysis")
    }


def validate_inputs(root, first):
    assert (root / "result/build.sha256").read_bytes() == (
        first / "result/build.sha256"
    ).read_bytes()
    for d in (root, first, root / "peers", first / "peers"):
        control = (d / "control.log").read_text()
        assert "PARENT_STILL_RUNNING" in control and "STEP_EXIT=0" in control
        assert "|COMPLETED|" in (d / "accounting.txt").read_text()
        assert "No KFD PIDs" in control
    with tarfile.open(first / "hwtrain.tgz") as earlier, tarfile.open(
        root / "recorder.tgz"
    ) as current:
        files = {p.name for p in earlier if p.isfile()}
        assert files == {p.name for p in current if p.isfile()}
        changed = {
            name
            for name in files
            if earlier.extractfile(name).read() != current.extractfile(name).read()
        }
        assert changed == {"inputs.sha256", "adapters/telemetry.py"}
    for folder, train, remote in ((root, "recorder", "recpeers"), (first, "hwtrain", "hwpeers")):
        with tarfile.open(folder / (train + ".tgz")) as a, tarfile.open(
            folder / "peers" / (remote + ".tgz")
        ) as b:
            for name in (
                "adapters/hardware.py",
                "adapters/telemetry.py",
                "adapters/runtime_events.py",
            ):
                assert a.extractfile(name).read() == b.extractfile(name).read()


def main():
    if not __debug__:
        raise SystemExit("verification requires enabled assertions")
    logging.disable(logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", type=Path, default=OUTPUT / "CCLD-RuntimeHardware")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    trials = ("control-dp3", "slow-dp5", "hang-tp5", "crash-pp2")
    real = [live(args.root / "result" / name) for name in trials]
    first = args.root / "first"
    validate_inputs(args.root, first)
    previous = [live(first / "result" / name) for name in trials]
    assert all(a["raw_channels"] < b["raw_channels"] for a, b in zip(real, previous))
    assert all(row["analysis"]["count"] == 0 for row in (real[0], previous[0]))
    baseline_replay = peers(first / "peers/result/peers.jsonl")
    summary = dict(
        scope="One node, DP2 TP2 PP2. Process-local faults only. Actual read-only devices. Plan-only Job.",
        live=real,
        usage=resource_usage(real),
        before_filtering=dict(
            scope="Same workload and monitor interval. The first version also retained channels without usable alarm criteria.",
            usage=resource_usage(previous),
            channels_per_read=previous[0]["raw_channels"],
            matched_revisions=baseline_replay["revised"],
            controls=baseline_replay["unchanged"],
        ),
        replay_scope="Two hosts replay earlier live batches. Sensor faults use temporary files. Only the read_only arm uses live sensors.",
        replay=peers(args.root / "peers/result/peers.jsonl"),
    )
    text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    dest = ROOT / "results/runtime-hardware.json"
    if args.write:
        dest.write_text(text)
    else:
        assert text == dest.read_text()
    print(text, end="")


if __name__ == "__main__":
    main()
