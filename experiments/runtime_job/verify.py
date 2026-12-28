"""Check live Job receipts against sensor-only counterfactuals on the same batches."""

from collections import Counter
from pathlib import Path
import argparse
import json
import logging

from .replay import play
from tools.replay_cm import OUTPUT, ROOT, lines, read


def equivalent(live, replay, *, sensor_change=False):
    """IDs are local to a receiver. All other fields and revision chains must match."""

    def chains(trace):
        groups = {}
        for i, frame in enumerate(trace):
            for row in frame["events"]:
                event = dict(row)
                key = event.pop("event_id")
                if sensor_change:
                    event.pop("hardware")
                chain = groups.setdefault(key, [])
                assert key and event["version"] == len(chain) + 1
                chain.append((i, event))
        return sorted(json.dumps(seq, sort_keys=True) for seq in groups.values())

    assert len(live) == len(replay)
    for a, b in zip(live, replay):
        for k in ("assessment", "common_update", "decision"):
            assert a[k] == b[k], (k, a[k], b[k])
    assert chains(live) == chains(replay), "event payloads or revision chains changed"


def select(frames, kind, domain):
    # Display only. Show the first complete version chain in the requested
    # domain, without feeding rank, onset or the answer into the receiver.
    first, last = {
        "slow": ("entry_skew", "slow"),
        "hang": ("wait", "wait_cleared"),
        "crash": ("process_exit", None),
    }[kind]
    for i, frame in enumerate(frames):
        for e in frame["events"]:
            if e["symptom"] != first or len(e["ranks"]) != 1 or e["common_update"] is None:
                continue
            if last is None:
                return i, e
            if (
                e["domain"] == domain
                and e["step"]
                and any(
                    r["event_id"] == e["event_id"] and r["symptom"] == last
                    for b in frames[i + 1 :]
                    for r in b["events"]
                )
            ):
                return i, e
    raise AssertionError(f"no complete {kind} example")


def outstanding(trace):
    last = {e["event_id"]: e["symptom"] for b in trace for e in b["events"]}
    return sum(s == "wait" for s in last.values())


def earlier(src):
    """Re-run the original failing capture without changing its recorded inputs."""
    live = lines(src / "batches.jsonl")
    fixed = list(play(src))
    assert [b["common_update"] for b in live] == [b["common_update"] for b in fixed]
    assert outstanding(live) == 1 and not outstanding(fixed)
    assert live[-1]["decision"][0] == "WAIT" and fixed[-1]["decision"][0] == "CONTINUE"
    return dict(
        source=str(Path("before/result") / src.name),
        original=live[-1]["decision"],
        replay=fixed[-1]["decision"],
        open_waits_before=outstanding(live),
        open_waits_after=outstanding(fixed),
        final_common=fixed[-1]["common_update"],
    )


def run_case(src):
    kind = src.name.split("-")[0]
    live = lines(src / "batches.jsonl")
    baseline = list(play(src))
    equivalent(live, baseline)
    layout = [lines(src / f"worker-{rank}.jsonl")[0] for rank in range(8)]
    devices = {r["rank"]: r["gpu_pci"] for r in layout}
    sensors = read(src / "sensors.json")
    mapped = {
        v["device"] for k, v in sensors.items() if "/drm/" in k and v["value"] is not None
    }
    assert set(devices.values()) == mapped and len(mapped) == 8 and None not in mapped
    assert all(v["value"] is not None for v in sensors.values())
    assert any("/edac/" in p for p in sensors)
    assert any("/infiniband/" in p and p.endswith("/state") for p in sensors)
    status = read(src / "cm-status.json")
    finish = read(src / "receipt.json")
    assert finish["collector"] == 0 and finish["caught_up"]
    assert finish["state"] == "finished" and finish["assessment"] == live[-1]["assessment"]
    assert not status["step_evidence"]["issue"]
    assert read(src / "manifest.json")["checkpoint"] is None
    assert not any(e["hardware"] for b in live for e in b["events"])
    counts = Counter(e["symptom"] for b in live for e in b["events"])
    if kind != "crash":
        assert finish["codes"] == [0] * 8 and finish["watch"] == 0
        assert finish["counts"]["entered"] == finish["counts"]["complete"]
        assert live[-1]["decision"] == ["CONTINUE", "progress_confirmed"]
        assert (
            not outstanding(live)
            and not status["open_operations"]
            and not status["waiting_pairs"]
        )
    assert all(b["decision"][0] in ("CONTINUE", "WAIT") for b in live)
    summary = dict(
        source=src.name,
        batches=len(live),
        deliveries_including_revisions=dict(sorted(counts.items())),
        open_waits_at_end=outstanding(live),
        final_common=live[-1]["common_update"],
        final_assessment=live[-1]["assessment"],
        final_decision=live[-1]["decision"],
    )
    if kind == "control":
        return summary
    i, event = select(live, kind, src.name.split("-")[1][:2].upper())
    rank = event["ranks"][0]
    assert live[i]["coverage"] == dict.fromkeys(("host", "gpu", "rdma"), "observed")
    # Compare to the private injection marker only after the decisions and selection.
    markers = [r for r in lines(src / f"worker-{rank}.jsonl") if r["event"] == "inject"]
    assert markers and all(m["action"] == kind and m["rank"] == rank for m in markers)
    if kind == "crash":
        assert counts["process_exit"] == 1 and event["exit_code"] == -9
        assert event["step"] is None and event["domain"] is None
        assert live[i]["assessment"] == "EXIT_NO_RECOVERY_POINT"
        assert live[i]["decision"][0] == "WAIT"
        assert finish["codes"][rank] == 137
        summary["job_memberships"] = status["first_exit_groups"]
        assert {g["axis"] for g in summary["job_memberships"]} == {"DP", "TP", "PP"}
    else:
        assert event["domain"] == markers[0]["axis"].upper()
        assert event["step"] in {m["step"] for m in markers}
        assert live[i]["decision"][0] == ("WAIT" if kind == "hang" else "CONTINUE")
    if kind == "slow":
        summary["first_slow_hint"] = next(
            e for b in live for e in b["events"] if e["symptom"] in ("slow", "entry_skew")
        )

    def signature(row):
        return {k: v for k, v in row.items() if k not in ("hardware", "event_id")}

    def change(gpu):
        run = list(play(src, at=i, gpu=gpu))
        equivalent(baseline, run, sensor_change=True)
        events = [r for r in run[i]["events"] if signature(r) == signature(event)]
        assert len(events) == 1
        for later in run[i + 1 :]:
            for r in later["events"]:
                if r["event_id"] == events[0]["event_id"]:
                    assert r["hardware"] == events[0]["hardware"]
        return events[0]

    matched = change(devices[rank])
    unrelated = change(devices[(rank + 1) % 8])
    host = change(None)
    assert [e["kind"] for e in matched["hardware"]] == ["gpu_ue"]
    assert matched["hardware"][0]["device"] == devices[rank]
    assert unrelated["hardware"] == []
    assert [e["kind"] for e in host["hardware"]] == ["memory_ue"]
    assert host["hardware"][0]["device"] is None
    if kind == "hang":
        end = next(
            j
            for j, b in enumerate(live)
            if any(
                r["event_id"] == event["event_id"] and r["symptom"] == "wait_cleared"
                for r in b["events"]
            )
        )
        assert outstanding(live[: end + 1]) and live[end]["decision"][0] == "WAIT"
        assert not outstanding(live[: end + 2]) and live[end + 1]["decision"][0] == "CONTINUE"
        summary["at_local_clearance"] = dict(
            batch_index=end,
            other_open_waits=outstanding(live[: end + 1]),
            decision=live[end]["decision"],
            next_decision=live[end + 1]["decision"],
        )
    return dict(
        summary,
        batch_index=i,
        job_at_receipt=dict(assessment=live[i]["assessment"], decision=live[i]["decision"]),
        live=event,
        replay_only=dict(
            matching_gpu=matched["hardware"],
            other_gpu=unrelated["hardware"],
            host_memory=host["hardware"],
        ),
        subsequent_updates=[
            r for b in live[i + 1 :] for r in b["events"] if r["event_id"] == event["event_id"]
        ],
    )


def verify_peers(path, cases):
    """Check the captured two-host run independently of its test process."""
    rows = lines(path)
    assert len(rows) == 9
    for case in cases:
        if "live" not in case:
            continue
        group = {e["arm"]: e for e in rows if e["source"] == case["source"]}
        assert group.keys() == {"matching_gpu", "other_gpu", "read_only"}
        for arm, result in group.items():
            assert result["job"] != result["reader"]
            original = result["original"]
            assert original == dict(case["live"], event_id=original["event_id"])
            assert [result["action"], result["reason"]] == case["job_at_receipt"]["decision"]
            assert result["replies"] > 0
            assert result["replies"] == result["requests"] + int(
                original["symptom"] == "process_exit"
            )
            if arm != "matching_gpu":
                assert result["updates"] == []
                continue
            (after,) = result["updates"]
            (finding,) = after["hardware"]
            assert after == dict(original, version=original["version"] + 1, hardware=[finding])
            assert finding["host"] == result["reader"] and finding["kind"] == "gpu_ue"
            assert finding["device"] == case["replay_only"]["matching_gpu"][0]["device"]
            assert 0 < finding["since_ns"] <= finding["observed_ns"]
        matched = group["matching_gpu"]
        case["two_host_replay"] = dict(
            job=matched["job"],
            reader=matched["reader"],
            first=matched["original"],
            matching_gpu_revision=matched["updates"][0],
            other_gpu_revisions=group["other_gpu"]["updates"],
            read_only_revisions=group["read_only"]["updates"],
        )


def main():
    if not __debug__:
        raise SystemExit("verification requires enabled assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", type=Path, default=OUTPUT / "CCLD-RuntimeJob/result")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    logging.disable(logging.WARNING)
    trials = ["control-dp3", "slow-dp5", "hang-tp5", "crash-pp2"]
    summary = dict(
        scope="One node, 8 devices, DP2 TP2 PP2. Live workload and plan-only Job.",
        replay_only="Counter deltas on temporary files. Other event fields and decisions checked against live.",
        cases=[run_case(args.root / name) for name in trials],
        regression=earlier(args.root.parent / "before/result/hang-tp5"),
    )
    verify_peers(args.root.parent / "peers/result/peers.jsonl", summary["cases"])
    text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    dest = ROOT / "results/runtime-events.json"
    if args.write:
        dest.write_text(text)
    else:
        assert text == dest.read_text()
    print(text, end="")


if __name__ == "__main__":
    main()
