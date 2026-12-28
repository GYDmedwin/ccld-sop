"""Offline audit of the guard experiments and Q3.2 allocation timelines."""

import argparse
import csv
import json
from datetime import datetime

from experiments.q32.verify import ROOT, get, only, rigid, rows, slog

outputs = ROOT.parent / "outputs"


def requests():
    """The older virtual clock stopped at OFFER. Count every hard request."""
    data = {}
    folder = outputs / "CCLD-Reserve/evidence"
    with (folder / "simulation.csv").open() as f:
        for r in csv.DictReader(f):
            key = (int(r["period_ms"]), int(r["late_ms"]), r["policy"])
            group = data.setdefault(key, {})
            assert r["trace"] not in group
            group[r["trace"]] = r
    assert len(data) == 16
    for (period, late, policy), traces in sorted(data.items()):
        assert set(traces) == set(map(str, range(64)))
        waits = []
        for r in traces.values():
            for job in ("a", "c"):
                sent, offer = int(r["req_" + job]), int(r["grant_" + job])
                assert offer == -1 or offer >= sent
                waits.append(None if offer == -1 else offer - sent)
        yield dict(
            refill_ms=period,
            first_late_ms=late,
            policy=policy,
            requests=len(waits),
            immediate=waits.count(0),
            offer_within_3s=sum(t is not None and t <= 3000 for t in waits),
            missing=waits.count(None),
            samples_s=round(
                sum(int(r["samples"]) for r in traces.values()) / (26 * len(traces)), 3
            ),
        )


def case(name):
    d = outputs / "CCLD-Q32/result" / name
    begin = get(d / "window.json")["start_ns"]
    events = rows(d / "events.jsonl")
    capacity, clocks, committed, host = rigid(d / "c")
    # check_steps has already removed the three warm-up updates.
    last, first = clocks[committed - 4 : committed - 2]
    submit = only(capacity, "submit")["mono"]
    readback = only(capacity, "readback")["mono"]
    inject = only(events, "inject")["mono"]
    assert (
        only(events, "interrupt")["mono"] <= last < inject < submit < readback < first
    )

    def sec(ns):
        return round(ns / 1e9, 4)

    # Use monotonic time for the job timeline and a difference within
    # slurmctld's own log for compare -> PASS. Never mix the two clocks.
    log = (d / "controller.log").read_text().splitlines()

    def date(line):
        return datetime.fromisoformat(line.split("]")[0][1:])

    released = only(rows(d / "a/capacity.jsonl"), "release")["node"]
    jobs = {v["JobId"]: k for k, v in only_snapshot(events).items()}
    decisions = []
    for i, line in enumerate(log):
        if "SOP_ASYNC compare " not in line:
            continue
        (x,) = slog(line, "SOP_ASYNC compare ")
        who = jobs[x["winner"]]
        assert who in ("a", "b", "d")
        # A gives back the old node. Ordinary jobs release the node they got.
        node = released if who == "a" else x["node"]
        history = [v for v in log[i + 1 :] if f"SOP_ASYNC state node={node} " in v]
        passed = next(v for v in history if "after=READY " in v and "reason=PASS" in v)
        path = history[: history.index(passed)]
        if who != "a":
            assert "after=LENT " in path[0] and f'owner={x["winner"]} ' in path[0]
            path = path[1:]
        else:
            assert (
                "reason=return_pending" in path[0]
                and f'owner={x["winner"]} ' in path[0]
            )
        assert any("after=SUSPECT " in v for v in path)
        assert not any("after=LEASED " in v or "after=LENT " in v for v in path)
        when = int(x["ms"]) * 1_000_000
        decisions.append(
            dict(
                winner=who,
                at_s=sec(when - begin),
                before_need=when < submit,
                between_commits_before_need=last < when < submit,
                issued=x["node"],
                returned=node,
                allocation_decision_to_return_pass_s=(
                    date(passed) - date(line)
                ).total_seconds(),
            )
        )
    return dict(
        scene=name,
        c_received=host,
        last_s=sec(last - begin),
        exit_injection_s=sec(inject - begin),
        need_s=sec(submit - begin),
        first_s=sec(first - begin),
        before_request_s=sec(submit - last),
        request_to_cm_readback_s=sec(readback - submit),
        readback_to_update_s=sec(first - readback),
        gap_s=sec(first - last),
        optional_decisions=decisions,
    )


def only_snapshot(events):
    (final,) = [
        e for e in events if e.get("phase") == "final" and e["event"] == "snapshot"
    ]
    return final["jobs"]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    result = dict(
        q32=[case(k) for k in ("move", "ordinary", "rigid", "early")],
        historical_offer_replay=list(requests()),
    )
    data = json.dumps(result, indent=2) + "\n"
    target = ROOT / "results/q33-audit.json"
    if parser.parse_args().write:
        target.write_text(data)
    assert data == target.read_text()
    print("Verified 4 Q3.2 timelines and 16 historical groups of 64 traces each")
