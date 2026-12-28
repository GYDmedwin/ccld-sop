"""Local audit of what each consumer needs. No service, Slurm or training calls."""

import argparse
from copy import deepcopy
import csv
from dataclasses import dataclass
from io import StringIO
import json
import logging
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from tools.controller_fixture import compile_controller
from tools.replay_cm import ROOT, OUTPUT, lines, read
from cluster_manager.runtime.step_evidence import StepEvidence
from experiments.one_side.replay_coverage import scenario, EXPECTED
from experiments.q32.verify import incremental_steps
from experiments.q3_joint.verify import records
from experiments.e0.verify import ORDER, GUARD_TWO
from experiments.eta.verify import ORDER as ETA_ORDER

RESULTS = ROOT / "results"
H = 12000


def receipts():
    """One ordered step, one authenticated generation. Vary delivery, not execution."""
    d = OUTPUT / "CCLD-Q1/evidence/result/interrupted"
    procs, steps = {}, {}
    for path in (d / "steps").glob("*.jsonl"):
        first = lines(d / "events" / path.name)[0]
        rank = first["rank"]
        assert first["kind"] == "process_start" and rank not in procs
        procs[rank] = first
        steps[rank] = lines(path)[:10]
        assert [x["iteration"] for x in steps[rank]] == list(range(1, 11))
        assert all(
            all(
                x[k] == first[k]
                for k in ("instance", "pid", "attempt", "epoch", "rank")
            )
            for x in steps[rank]
        )
    assert sorted(procs) == list(range(8))
    assert len({(p["attempt"], p["epoch"]) for p in procs.values()}) == 1
    prefix = StepEvidence(8)
    for i in range(9):
        for r in range(8):
            prefix.observe(steps[r][i], procs[r])
        prefix.advance(None)
    assert prefix.updated == prefix.common == 9

    def deliver(state, r, **changes):
        state.observe(dict(steps[r][9], **changes), procs[r])
        state.advance(None)

    # No duplicate after an already closed step is needed in the 7/8 example.
    # For the full grid an exact duplicate of the most recent vote is legal.
    transitions = {}
    for mask in range(256):
        s = deepcopy(prefix)
        for r in range(8):
            if mask & (1 << r):
                deliver(s, r)
        assert s.updated == (10 if mask == 255 else 9) and s.issue is None
        for r in range(8):
            after = deepcopy(s)
            deliver(after, r)
            assert after.issue is None
            done = (mask | (1 << r)) == 255
            assert (after.updated == 10) == done
            transitions[mask, r] = after.updated

    # Witnesses for all 8 possible last reporters, with the same next receipt.
    twins = []
    for missing in range(8):
        other = (missing + 1) % 8
        a, b = (transitions[255 ^ (1 << r), missing] for r in (missing, other))
        assert (a, b) == (10, 9)
        twins.append(
            dict(missing=[missing, other], next_rank=missing, common_after=[a, b])
        )

    cases = {}
    for case in ("agree", "all_skip", "one_skip", "sample_mismatch", "old_instance"):
        s = deepcopy(prefix)
        for r in range(8):
            patch = {}
            if case == "all_skip" or (r == 7 and case == "one_skip"):
                patch["skipped"] = True
            if r == 7 and case == "sample_mismatch":
                patch["consumed_samples"] = steps[r][9]["consumed_samples"] + 1
            if r == 7 and case == "old_instance":
                patch["instance"] = "retired"
            deliver(s, r, **patch)
        cases[case] = dict(common=s.common, updated=s.updated, issue=s.issue)
    assert cases["all_skip"] == dict(common=10, updated=9, issue=None)
    assert cases["old_instance"] == dict(common=9, updated=9, issue=None)
    assert (
        cases["one_skip"]["issue"]
        == cases["sample_mismatch"]["issue"]
        == "outcome_or_sample_mismatch"
    )
    return dict(
        step=10,
        workers=8,
        masks=256,
        transitions=len(transitions),
        twins=twins,
        outcomes=cases,
    )


def job():
    base = OUTPUT / "CCLD-Switch/evidence/a4/result/node-0/stay1"
    coverage = {k: scenario(base, k) for k in EXPECTED}
    assert list(coverage.values()) == read(RESULTS / "step-coverage.json")
    assert all(coverage[k]["action"] == v for k, v in EXPECTED.items())
    for k in ("confirmed", "ahead"):
        x = coverage[k]
        assert (
            x["common_step"] == 89
            and not x["missing_or_stale"]
            and not x["writer_failed"]
        )
    assert coverage["ahead"]["watermark_mismatch"] == [8]
    assert coverage["confirmed"]["watermark_mismatch"] == []
    assert (
        coverage["one_missing"]["missing_or_stale"]
        == coverage["exit"]["missing_or_stale"]
        == [8]
    )
    return dict(
        prefix=89,
        controlled_coverage={k: v["action"] for k, v in coverage.items()},
    )


@dataclass(frozen=True)
class Quote:
    remaining: int
    replay: int
    fast_us: int
    stay_us: int
    pause_ms: int

    @classmethod
    def parse(cls, row):
        q = cls(*(int(row[k]) for k in ("left", "redo", "fast_us", "stay_us", "pause")))
        assert (
            0 < q.fast_us < q.stay_us
            and q.remaining > 0
            and 0 <= q.replay <= int(row["step"])
        )
        return q

    def variable_summary(self):
        # Costs have microsecond units. Widen to 64 bits before multiplying in C.
        return (
            self.remaining,
            self.stay_us,
            self.fast_us,
            self.pause_ms * 1000 + self.replay * self.fast_us,
        )

    def summary(self):
        moved = max(0, H - self.pause_ms) * 1000 // self.fast_us
        stay = H * 1000 // self.stay_us
        return (max(0, min(self.remaining, moved - self.replay) - stay), self.stay_us)


def project(summary, age_ms):
    gain, stay_us = summary
    assert age_ms >= 0
    return max(0, gain - age_ms * 1000 // stay_us)


def project_window(summary, age_ms, window_ms):
    remaining, stay, fast, cost = summary
    assert age_ms >= 0 and window_ms >= 0
    cap = max(0, window_ms * 1000 - cost) // fast
    return max(
        0, min(remaining, cap) - window_ms * 1000 // stay - age_ms * 1000 // stay
    )


def subwindows():
    # Only look at the controller prefix ending in a forecast. No actual PASS
    # time, outcome or subsequent price is used to recover the two scores.
    rows = []
    for run, arms in ETA_ORDER.items():
        for arm in arms:
            for w in range(4):
                p = (
                    OUTPUT
                    / "CCLD-ETA"
                    / run
                    / "result"
                    / arm
                    / f"w{w}"
                    / "controller.log"
                )
                latest = None
                for line in p.read_text().splitlines():
                    for price in records(line, "price"):
                        latest = price
                    for f in records(line, "forecast"):
                        delay = int(f["eta"])
                        if not delay:
                            continue
                        assert latest and 0 < delay < H
                        q = Quote.parse(latest)
                        age = int(f["ms"]) - int(latest["ms"])
                        later = project_window(
                            q.variable_summary(), age + delay, H - delay
                        )
                        assert later == int(f["move_later"])
                        rows.append(
                            dict(
                                run=run,
                                arm=arm,
                                wave=w,
                                delay_ms=delay,
                                residual_gain=later,
                                rolling_gain=project(q.summary(), age + delay),
                            )
                        )
    return rows


def native_check(quotes):
    data = "".join(
        f"{q.remaining} {q.replay} {q.fast_us} {q.stay_us} {q.pause_ms} {q.summary()[0]}\n"
        for q in quotes
    )
    with TemporaryDirectory() as tmp:
        exe = compile_controller(Path(tmp), "information")
        result = subprocess.run([exe], text=True, input=data, capture_output=True)
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == ["ok"] * len(quotes)
    return len(quotes) * (H + 1)


def archive():
    # The FCFS arm ignores scores. The ETA arm can change the endpoint.
    # Freeze eligibility and the event history at each paired decision.
    for family, order, count in (
        ("E0", {**ORDER, **GUARD_TWO}, 3),
        ("ETA", ETA_ORDER, 4),
    ):
        for run, arms in order.items():
            for arm in arms:
                if arm not in ("joint", "live"):
                    continue
                for w in range(count):
                    path = (
                        OUTPUT
                        / f"CCLD-{family}"
                        / run
                        / "result"
                        / arm
                        / f"w{w}"
                        / "controller.log"
                    )
                    yield family, run, arm, w, path.read_text()


def contests():
    rows, prices = [], []
    for family, run, arm, w, log in archive():
        # One optional mover per archived wave. Scan in log order even at equal ms.
        stream = []
        for line in log.splitlines():
            for price in records(line, "price"):
                q = Quote.parse(price)
                if stream:
                    prev = stream[-1][0]
                    assert (price["request"], price["job"]) == (
                        prev["request"],
                        prev["job"],
                    )
                    assert int(price["ms"]) >= int(prev["ms"])
                    if int(price["step"]) == int(prev["step"]):
                        assert int(price["redo"]) < int(prev["redo"])
                        assert price["basis_ms"] == prev.get("basis_ms", prev["ms"])
                    else:
                        assert int(price["step"]) > int(prev["step"])
                stream.append((price, q))
                prices.append(q)
            for c in records(line, "compare"):
                if "0" in (c["move"], c["ordinary"]):
                    continue
                assert int(c["window"]) == H and c["move"] == stream[-1][0]["job"]
                now = int(c["ms"])
                first, latest = stream[0], stream[-1]
                ordinary = int(c["work"])
                basis = int(latest[0].get("basis_ms", latest[0]["ms"]))
                age = now - basis
                initial_age = now - int(first[0]["ms"])
                ref = incremental_steps(H, now, basis, vars(latest[1]))
                assert ref == int(c["gain"])

                def choice(g):
                    return "move" if g > ordinary else "ordinary"

                assert c["winner"] == (c["move"] if ref > ordinary else c["ordinary"])
                scores = dict(
                    first_static=first[1].summary()[0],
                    first_aged=project(first[1].summary(), initial_age),
                    latest_static=latest[1].summary()[0],
                    latest_aged=project(latest[1].summary(), age),
                )
                assert scores["latest_aged"] == ref
                rows.append(
                    dict(
                        family=family,
                        run=run,
                        arm=arm,
                        wave=w,
                        at_ms=now,
                        first_age_ms=initial_age,
                        age_ms=age,
                        first_step=first[0]["step"],
                        latest_step=latest[0]["step"],
                        ordinary=ordinary,
                        actual_gain=ref,
                        winner=choice(ref),
                        **scores,
                    )
                )
    return rows, prices


def summarize(rows):
    result = {
        "comparisons": len(rows),
        "reference_move_wins": sum(x["winner"] == "move" for x in rows),
    }
    for k in ("first_static", "first_aged", "latest_static", "latest_aged"):
        result[k] = dict(
            move_wins=sum(x[k] > x["ordinary"] for x in rows),
            score_changes=sum(x[k] != x["actual_gain"] for x in rows),
            winner_changes=sum(
                (x[k] > x["ordinary"]) != (x["winner"] == "move") for x in rows
            ),
        )
    return result


def report():
    rows, prices = contests()
    grid = native_check(prices)
    groups = {
        "all": rows,
        "E0_primary": [
            x for x in rows if x["family"] == "E0" and x["run"] != "guard-two"
        ],
        "E0_supplement": [x for x in rows if x["run"] == "guard-two"],
        **{name: [x for x in rows if x["family"] == name] for name in ("E0", "ETA")},
    }
    data = dict(
        receipts=receipts(),
        job=job(),
        scheduler=dict(
            horizon_ms=H,
            accepted_prices=len(prices),
            age_checks=grid,
            fixed_window={k: summarize(v) for k, v in groups.items()},
            shorter_windows=subwindows(),
        ),
    )
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return data, out.getvalue()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data, table = report()
    for ext, text in (("json", json.dumps(data, indent=2) + "\n"), ("csv", table)):
        dst = RESULTS / f"information.{ext}"
        if args.write:
            dst.write_text(text)
        elif dst.read_text() != text:
            raise AssertionError(f"archive output changed: {dst}")
    print("Verified", data["scheduler"])
