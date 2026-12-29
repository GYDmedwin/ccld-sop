"""Audit natural Job grants with serial or concurrent receiver-side QP checks.

Both arms use eager Job dispatch and background observation. Only the local
rank-0 receiver and its Job listener share the clock used for these spans.
"""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
import re

from experiments.job_gate import eager_score as eager, urgent_score as base
from experiments.one_side.verify import lines

TRIAL = re.compile(r"(probe|fan)([1-9][0-9]*)")
MODES = ("probe", "fan")
POINTS = ("submitted", "woke", "received", "closed", "verified", "checked")
STAGES = ("poll", "recv", "close", "verify", "recheck")


def span(start, end):
    """Compare counters only within one thread. Missing counters stay missing."""
    assert 0 < start["mono"] <= end["mono"]

    def change(key, scale=1):
        a, b = start[key], end[key]
        assert all(type(i) is int and i >= -1 for i in (a, b))
        if -1 in (a, b):
            return None
        assert a <= b, f"regressing {key}"
        return b - a if scale == 1 else (b - a) / scale

    # Wall, thread CPU and run-queue wait are sampled separately. CPU can
    # slightly exceed wall time. Time off CPU can include blocking in the driver.
    return dict(
        wall_ms=change("mono", 1e6),
        cpu_ms=change("cpu", 1e6),
        wait_ms=change("wait", 1e6),
        nvcsw=change("nvcsw"),
        nivcsw=change("nivcsw"),
    )


def dispatch(trace, mode, request, approved, command, wc, *, record):
    metrics, details = eager.dispatch(trace, "eager", request, approved, command, wc)
    assert not details["observe_first"], "expected natural arrival"
    (sent,) = [x["end"] for x in trace if x["phase"] == "listen"]
    report = command["report"]
    assert mode in MODES and record["fan"] is (mode == "fan")
    assert record["request"] == command["request"] and record["rank"] == report["dst"] == 0
    assert all(record[k] == report[k] for k in ("cid", "seq", "pid"))
    assert record["bytes"] == 56
    assert all(type(record[k]) is int and record[k] >= 1 for k in ("polls", "reads"))
    assert record["reads"] <= record["polls"]
    helpers = record["helpers"]
    assert type(helpers) is int and 0 <= helpers <= (2 if record["fan"] else 0)

    stamps = [record["points"][k] for k in POINTS]
    submitted, woke, _, _, verified, checked = (p["mono"] for p in stamps)
    assert request <= submitted and command["decided_ns"] <= woke and checked <= approved
    stages = {k: span(a, b) for k, a, b in zip(STAGES, stamps, stamps[1:])}
    metrics.update({k + "_ms": s["wall_ms"] for k, s in stages.items()})
    # sendall's return may be recorded after poll wakes. Do not clip that
    # signed offset or count the wait for the Job decision twice.
    finish_to_woke = woke - sent
    tail = approved - checked
    post_wake = sum(b["mono"] - a["mono"] for a, b in zip(stamps[1:], stamps[2:]))
    assert (finish_to_woke + post_wake + tail) / 1e6 == metrics["finish_to_approved_ms"]
    metrics.update(
        request_to_submitted_ms=(submitted - request) / 1e6,
        finish_to_woke_ms=finish_to_woke / 1e6,
        checked_to_approved_ms=tail / 1e6,
    )

    paths = []
    intervals = []
    assert [p["lane"] for p in record["paths"]] == [1, 2, 3]
    for path in record["paths"]:
        a, b = path["begin"], path["end"]
        assert path["ok"] is True and verified <= a["mono"] <= b["mono"] <= checked
        paths.append(dict(lane=path["lane"], **span(a, b)))
        metrics[f"query_{path['lane']}_ms"] = paths[-1]["wall_ms"]
        intervals.append((a["mono"], b["mono"]))
    # Charge each interval once, including a possible three-way overlap.
    edges = sorted({edge for pair in intervals for edge in pair})
    union, overlap = 0, 0
    for start, stop in zip(edges, edges[1:]):
        active = sum(a <= start < b for a, b in intervals)
        assert active <= 1 + helpers
        if active:
            union += stop - start
        if active >= 2:
            overlap += stop - start
    metrics["query_union_ms"] = union / 1e6
    metrics["query_overlap_ms"] = overlap / 1e6
    metrics["recheck_uncovered_ms"] = (checked - verified - union) / 1e6
    metrics["max_path_ms"] = max(p["wall_ms"] for p in paths)
    details["receiver"] = dict(
        helpers=helpers, polls=record["polls"], reads=record["reads"], stages=stages, paths=paths
    )
    return metrics, details


def trial(path):
    (record,) = lines(path / "receiver-0.jsonl")
    row = base.trial(path, pattern=TRIAL, inspect=partial(dispatch, record=record))
    row["receiver"] = row["dispatch"].pop("receiver")
    return row


def score(folders):
    result = base.score(folders, pattern=TRIAL, modes=MODES, check=trial)
    for mode in MODES:
        rows = [x for x in result["trials"] if x["mode"] == mode]
        result["counts"][mode].update(
            served_early=sum(x["dispatch"]["served_early"] for x in rows),
            at_request=dict(Counter(x["dispatch"]["at_request"] for x in rows)),
            helpers=dict(Counter(x["receiver"]["helpers"] for x in rows)),
        )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--incident", action="store_true", help="audit one node-0 trial directory without a paired run"
    )
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if not __debug__:
        raise RuntimeError("verification requires Python assertions")
    if args.incident:
        if len(args.folders) != 1 or not TRIAL.fullmatch(args.folders[0].name):
            parser.error("--incident expects one probe or fan trial directory")
        result = trial(args.folders[0])
    else:
        result = score(args.folders)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
