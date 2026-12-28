"""Vary only the newest usable checkpoint in paired, fixed-dispatch decisions."""

import argparse
import csv
from dataclasses import replace
from io import StringIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from experiments.information.verify import Quote, archive, records, project, RESULTS
from tools.controller_fixture import compile_controller


def inputs():
    for family, run, arm, wave, log in archive():
        previous = set()
        for line in log.splitlines():
            for row in records(line, "price"):
                q = Quote.parse(row)
                checkpoint = int(row["step"]) - q.replay
                previous.add(checkpoint)
            for d in records(line, "compare"):
                if "0" in (d["move"], d["ordinary"]):
                    continue
                earlier = max(c for c in previous if c < checkpoint)
                age = int(d["ms"]) - int(row["ms"])
                assert 0 <= earlier < checkpoint and age >= 0
                assert q.summary()[0] >= int(d["gain"])
                assert project(q.summary(), age) == int(d["gain"])
                yield (family, run, arm, wave, d, q, age, checkpoint, earlier)


def run(exe, q, age, work):
    data = (
        f"{q.remaining} {q.replay} {q.fast_us} {q.stay_us} {q.pause_ms} {age} {work}\n"
    )
    gain, winner = subprocess.check_output([exe], text=True, input=data).split()
    assert int(gain) == project(q.summary(), age)
    assert winner == ("A" if int(gain) > work else "B")
    return int(gain), winner


def compare():
    source = list(inputs())
    bids = sorted({int(v[4]["work"]) for v in source})
    rows = []
    with TemporaryDirectory() as tmp:
        exe = compile_controller(Path(tmp), "checkpoint_scope")
        lines = ["checkpoint_arrival,retained_replay,score,winner"]
        for mode in ("first", "late", "aged"):
            observed = subprocess.check_output(
                [exe, mode], input="232 0 45554 157021 3623 114 102\n", text=True
            )
            lines.append(mode + "," + observed.strip())
        assert lines[1:] == ["first,0,107,A", "late,0,107,A", "aged,0,106,A"]
        arrival = "\n".join(lines) + "\n"
        for family, name, arm, wave, d, q, age, new, old in source:
            for b in bids:
                latest, got = run(exe, q, age, b)
                prior, other = run(exe, replace(q, replay=q.replay + new - old), age, b)
                assert latest >= prior
                if b == int(d["work"]):
                    assert d["winner"] == d["move" if got == "A" else "ordinary"]
                rows.append(
                    dict(
                        family=family,
                        run=name,
                        arm=arm,
                        wave=wave,
                        dispatch_ms=d["ms"],
                        observed_B=int(d["work"]),
                        fixed_B=b,
                        newest=new,
                        previous=old,
                        gain_latest=latest,
                        gain_previous=prior,
                        choice_latest=got,
                        choice_previous=other,
                    )
                )
    return rows, arrival


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="write the repaired receiver output, preserving original records",
    )
    args = parser.parse_args()
    rows, arrival = compare()
    assert (
        len(rows) == 135
        and sum(r["choice_latest"] != r["choice_previous"] for r in rows) == 20
    )
    for b in sorted({r["fixed_B"] for r in rows}):
        paired = [r for r in rows if r["fixed_B"] == b]
        print(
            b,
            len(paired),
            sum(r["choice_latest"] != r["choice_previous"] for r in paired),
            sum(r["choice_latest"] == "A" for r in paired),
            sum(r["choice_previous"] == "A" for r in paired),
        )
    buf = StringIO()
    out = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    for name, content in (
        ("checkpoint-scope.csv", buf.getvalue()),
        ("checkpoint-arrival-fixed.csv", arrival),
    ):
        if args.write and name.endswith("-fixed.csv"):
            (RESULTS / name).write_text(content)
        else:
            assert (RESULTS / name).read_bytes() == content.encode(), name
