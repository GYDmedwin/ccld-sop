"""Compare the same asynchronous probe with and without mid-observation service."""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
import re
from statistics import median

from experiments.job_gate import urgent_score as base

TRIAL = re.compile(r"(urgent|eager)([1-9][0-9]*)")
MODES = ("urgent", "eager")
STAGES = ("collect", "relay", "events", "priority", "evaluate", "publish")


def windows(trace, listen):
    """Reconstruct complete main-thread ticks, ignoring concurrent probe records."""
    normal = tuple(k for k in STAGES if k != "priority")
    batch = []
    for row in trace:
        if row["phase"] in STAGES:
            batch.append(row)
        if row["phase"] != "tick":
            continue
        # During startup and teardown the runner need not run a full evaluation.
        if 0 < row["common"] < base.END:
            # In the controlled fixture only the extra tick checks the socket.
            check = listen["mode"] == "eager" and (
                not listen["observe_first"] or listen["ready"] <= row["begin"] <= listen["read"]
            )
            stages = STAGES if check else normal
            assert tuple(s["phase"] for s in batch) == stages, "missing or reordered stage"
            assert batch[0]["begin"] == row["begin"] and batch[-1]["end"] <= row["end"]
            assert all(a["end"] == b["begin"] for a, b in zip(batch, batch[1:]))
            yield row, {s["phase"]: s for s in batch}
        batch = []
    assert not batch, "unfinished tick"


def dispatch(trace, mode, request, approved, command, wc):
    metrics, details = base.dispatch(trace, mode, request, approved, command, wc)
    (listen,) = [x for x in trace if x["phase"] == "listen"]
    early = listen["served_early"]
    assert type(early) is bool and (not early or mode == "eager")
    assert listen["at"] == ("events" if early else "idle")
    # A connection can be accepted earlier than the full request becomes readable.
    ready, read, sent = (listen[k] for k in ("ready", "read", "end"))
    # The listener stamps the return from sendall. The native receiver can
    # validate its permit either before or after the listener records that stamp.
    metrics["listener_finish_ms"] = (sent - request) / 1e6
    metrics["finish_to_approved_ms"] = (approved - sent) / 1e6
    active = list(windows(trace, listen))
    at_request = "idle"
    serviced = []
    checks = []
    for tick, stages in active:
        if tick["begin"] <= request < tick["end"]:
            at_request = next(
                (k for k, t in stages.items() if t["begin"] <= request < t["end"]), "tick_end"
            )
        if tick["begin"] < sent and read < tick["end"]:
            # No partially handled event batch and no interleaved publication.
            assert early
            p = stages["priority"]
            assert p["begin"] <= read <= sent <= p["end"]
            serviced.append(tick)
        elif "priority" in stages:
            p = stages["priority"]
            if p["end"] <= ready or p["begin"] >= sent:
                checks.append(p["end"] - p["begin"])
    assert len(serviced) == int(early)
    if details["observe_first"]:
        # Both arms must run the same extra real pass after socket readiness.
        (extra,) = [t for t, _ in active if ready <= t["begin"] <= read]
        assert extra == serviced[0] if early else extra["end"] <= read
    metrics["idle_check_us"] = median(checks) / 1e3 if checks else 0.0
    metrics["priority_overlap_ms"] = sum(
        max(0, min(p["end"], command["received_ns"]) - max(p["begin"], request))
        for p in trace if p["phase"] == "priority"
    ) / 1e6
    details.update(
        at_request=at_request, served_early=early, at=listen["at"], idle_checks=len(checks)
    )
    return metrics, details


def score(folders):
    verify = partial(base.trial, pattern=TRIAL, inspect=dispatch)
    result = base.score(folders, pattern=TRIAL, modes=MODES, check=verify)
    for mode in MODES:
        rows = [x["dispatch"] for x in result["trials"] if x["mode"] == mode]
        result["counts"][mode].update(
            served_early=sum(x["served_early"] for x in rows),
            at_request=dict(Counter(x["at_request"] for x in rows)),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(base.compare(args.folders, check=score), indent=2, allow_nan=False))
