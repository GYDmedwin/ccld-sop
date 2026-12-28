"""Within-trace receiver counterfactuals. These are rankings, never outcomes.

Use accepted prices and bounded worker prefixes before the first dispatch.
Reuse the exact admission time, competitor, review forecast and first expiry.
"""

from pathlib import Path
import csv
import io
import subprocess
import sys
from tempfile import TemporaryDirectory
from experiments.equal.verify import BASE, get, records, rows, only
from experiments.eta_live.verify import estimate
from experiments.q32.verify import incremental_steps
from tools.controller_fixture import compile_controller


def recent_step_us(d, k, width, cutoff_ms):
    # Diagnostic only. Condition on the same last common step CM had priced.
    # Require both workers' receipts, no future updates and no cross-host clock.
    durations = []
    for rank in range(2):
        path = d / "a" / ("worker-%d.jsonl" % rank)
        done = {}
        for r in rows(path):
            if r["event"] != "update":
                continue
            assert r["rank"] == rank and r["mono"] < (cutoff_ms + 1) * 10**6
            done[r["step"]] = r["mono"]
            if r["step"] == k:
                break
        assert list(done) == list(range(1, k + 1))
        durations.append(done[k] - done[k - width])
    return max(durations) // (1000 * width)


def opportunities(d, hist):
    cfg = get(d / "provision.json")
    assert cfg["policy"] == "D"
    ctrl = (d / "controller.log").read_text()
    event = records(ctrl, "compare")[0]
    at = int(event["ms"])
    start = ctrl.split("SOP_ASYNC compare ", 1)[0]
    prices = records(start, "price")
    typical = records(start, "typical")
    assert len(prices) == len(typical)
    assert len(set(p["request"] for p in prices)) == 1
    first = prices[0]
    ident = first["job"]
    actual = "a" if event["winner"] == ident else "b"
    assert event["node"] == "v0003" and event["ordinary"] != "0"
    original = only(
        [
            x
            for x in rows(d / "a/capacity.jsonl")
            if x["event"] == "move" and x["request"]["request_id"] == first["request"]
        ],
        "move",
    )["source"]
    cap = cfg["arrivals"]["b"][1]
    cp = lambda r: int(r["step"]) - int(r["redo"])
    saves = [i for i, r in enumerate(prices) if not i or cp(r) != cp(prices[i - 1])]
    # Filtering the same prefix costs no access to future versions. At an
    # equal step preserve the original time basis rather than resetting it.
    for policy, i in (
        ("I", 0),
        ("E", saves[-1]),
        ("D", -1),
        ("progress", -1),
        ("R8", -1),
        ("R16", -1),
        ("R32", -1),
    ):
        r, t = prices[i], typical[i]
        k = int(r["step"])
        if policy == "progress":
            # A single-field intervention. Keep fresh progress and the *same*
            # checkpoint but revert the per-update duration to E's last report.
            r = dict(r, stay_us=prices[saves[-1]]["stay_us"])
            t = dict(t, stay_us=typical[saves[-1]]["stay_us"])
        elif policy.startswith("R"):
            us = recent_step_us(d, k, int(policy[1:]), int(r["ms"]))
            r, t = dict(r, stay_us=us), dict(t, stay_us=us)
        age = at - int(r["basis_ms"])
        assert all(r[w] == t[w] for w in ("request", "job", "ms", "basis_ms"))
        left = int(r["left"])
        redo = int(r["redo"])

        def beneficial(by):
            return left * int(by["stay_us"]) - age * 1000 > int(by["pause"]) * 1000 + (
                left + redo
            ) * int(by["fast_us"])

        eligible = beneficial(t) and beneficial(r)
        gain = incremental_steps(
            12000,
            at,
            at - age,
            dict(
                stay_us=int(r["stay_us"]),
                pause_ms=int(r["pause"]),
                fast_us=int(r["fast_us"]),
                remaining=left,
                replay=redo,
            ),
        )
        baseline = "a" if gain > int(event["work"]) else "b"
        # Match the original price and all inspection records. Only selected
        # quote fields change. The last record is the one consumed by estimate.
        projected = (
            start
            + "\nSOP_ASYNC price "
            + " ".join(f"{k}={v}" for k, v in r.items())
            + "\n"
        )
        pick, costs = estimate(
            projected,
            at,
            event["node"],
            hist,
            cap,
            original,
            60000,
            baseline,
            ordinary_key="b",
        )
        if not eligible:
            pick = "b"
        if policy == "D":
            assert actual == pick and int(event["gain"]) == (gain if eligible else 0)
            if eligible:
                observed = records(start, "orders")[0]
                assert all(str(v) == observed[k] for k, v in costs.items())
        fixture = (
            left,
            redo,
            int(r["fast_us"]),
            int(r["stay_us"]),
            int(r["pause"]),
            age,
            hist["ordinary_us"],
            hist["boot_ms"],
            cap,
            costs["cycle"],
            costs["eta"],
            int(first["ms"]) + 60000 - at,
            0,
        )
        yield dict(
            case=d.name,
            policy=policy,
            at_ms=at,
            step=k,
            cp=k - redo,
            age_ms=age,
            stay_us=int(r["stay_us"]),
            eligible=int(eligible),
            **costs,
            selected=pick,
            observed_full=actual,
        ), fixture


def main(write):
    live = BASE / "live/result"
    hist = get(live / "calibrate/measured.json")
    tests = [
        x for path in sorted(live.glob("*-D-*")) for x in opportunities(path, hist)
    ]
    assert len(tests) == 56
    # The older receiver test fixture models the two-order comparison,
    # so compare the native ranking only after the shared MOVE2 gate.
    eligible = [(row, case) for row, case in tests if row["eligible"]]
    with TemporaryDirectory() as tmp:
        exe = compile_controller(Path(tmp), "eta_live")
        cases = "".join(" ".join(map(str, c)) + "\n" for _, c in eligible)
        out = subprocess.check_output([str(exe), "2"], input=cases, text=True)
        assert out.splitlines() == [
            "A" if row["selected"] == "a" else "D" for row, _ in eligible
        ]
    stream = io.StringIO()
    w = csv.DictWriter(stream, list(tests[0][0]), lineterminator="\n")
    w.writeheader()
    w.writerows(x for x, _ in tests)
    path = BASE / "prefixes.csv"
    if write:
        path.write_text(stream.getvalue())
    assert stream.getvalue() == path.read_text()
    for name in ("I", "E", "progress", "R8", "R16", "R32"):
        print(
            "Changes vs D",
            name,
            [
                x["case"]
                for x, _ in tests
                if x["policy"] == name and x["selected"] != x["observed_full"]
            ],
        )


if __name__ == "__main__":
    main("--write" in sys.argv)
