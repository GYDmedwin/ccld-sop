"""Re-use Q3.3 proof checks; separately reconstruct time-causal controller inputs."""

import argparse, json
from pathlib import Path
from experiments.q33.verify import (
    audited_case,
    audited_group,
    calibration,
    find,
    get,
    reference,
    rows,
    seconds,
    slog,
    target,
    ROOT,
)
from experiments.q34.package import GROUPS, extend
from experiments.q34.trace import snapshots, GOAL
from experiments.q34.backtest import quantile


def case(d, hist, ref):
    cfg = get(d / "provision.json")
    variant, pattern = d.name.split("-")
    assert cfg["scene"] == d.name and not cfg["fail_once"]
    assert cfg["private"] == dict(a=False, c=True) and cfg["allow"] == (
        variant != "fixed"
    )
    assert cfg["window_ms"] == 28000 and cfg["arrivals"] == dict(
        b=[350, 114], d=[9600, 40]
    )
    assert cfg["faults"] == (
        dict(a=8100, c=10400) if pattern == "pair" else dict(c=8100, a=18500)
    )
    feed = cfg["reports"]
    assert (d / "limits").read_text().split() == [
        "2",
        "0",
        "adaptive" if feed else "standby",
    ]
    days = {"d262": [262], "d263": [263], "change": [262, 263]}.get(variant, [])
    raw = snapshots()
    assert feed == [
        dict(at_ms=i * 7000, day=day, bins=raw[str(day)]) for i, day in enumerate(days)
    ]
    events = rows(d / "events.jsonl")
    begin = get(d / "window.json")["start_ns"]
    log = (d / "controller.log").read_text()
    estimates = slog(log, "SOP_ASYNC pressure ")
    records = []
    for src, msg, row in zip(feed, find(events, "pressure"), estimates, strict=True):
        assert all(msg[k] == v for k, v in src.items())
        assert src["day"] == int(row["rev"]) and src["bins"] == list(
            map(int, row["hist"].split(","))
        )
        k = quantile(src["bins"])
        assert int(row["target"]) == k and int(row["goal"]) == GOAL
        assert int(row["samples"]) == sum(src["bins"])
        assert int(row["rank"]) == (sum(src["bins"]) * GOAL + 9999) // 10000
        assert int(row["ms"]) * 1_000_000 <= msg["mono"]
        assert (
            msg["mono"] < begin
            if not src["at_ms"]
            else msg["mono"] >= begin + src["at_ms"] * 1_000_000
        )
        records.append(
            dict(
                day=src["day"],
                depths=src["bins"],
                reserve=k,
                at_s=seconds(msg["mono"] - begin),
            )
        )
    # One ready public node. After yielding, two jobs would rely on it.
    quota = records[0]["reserve"] if records else 1
    expected = cfg["allow"] and min(quota, 2) <= 1
    x = audited_case(d, hist, ref, cfg, expect_loan=expected)
    stock = slog(log, "SOP_ASYNC stock ")
    for s in stock:
        margin = int(s["ready"]) - int(s["guard"])
        assert int(s["short"]) == max(0, -margin) and int(s["spare"]) == max(0, margin)
    if records:
        assert any(
            int(s["rev"]) == days[0] and s["ready"] == "1" and s["guard"] == "1"
            for s in stock
        )
    assert x["recovery"]["a"]["path"] == "pool"
    assert (x["recovery"]["c"]["path"] == "pool") == expected
    if expected:
        assert x["updates_28s"]["b"] == 114
        assert x["loan"]["consent_s"] < x["loan"]["release_s"] < x["loan"]["pass_s"]
        if pattern == "pair":
            assert x["recovery"]["c"]["request_s"] < x["loan"]["b_complete_s"]
            assert x["recovery"]["c"]["readback_s"] > x["loan"]["b_eligible_again_s"]
    else:
        assert x["updates_28s"]["b"] == 0 and x["ordinary"]["b"]["start_s"] > 28
        assert not any(r["action"] == "YIELD" for r in slog(log, "SOP_ASYNC standby "))
    if variant == "change":
        second = records[-1]
        assert (
            x["ordinary"]["b"]["start_s"]
            < second["at_s"]
            < x["recovery"]["c"]["before_s"]
        )
        assert any(
            s["rev"] == "263"
            and s["ready"] == "1"
            and s["guard"] == "2"
            and s["short"] == "1"
            for s in stock
        )
        assert (
            target(events, "finished", "b")["mono"]
            > find(events, "pressure")[-1]["mono"]
        )
    x["forecasts"] = records
    x["lent"] = bool(x["loan"])
    return x


def batch(folder, names, check=False, archive_only=False):
    result = audited_group(folder, names, check, extend, archive_only)
    ref = reference(0)
    h = calibration(result / "calibrate", ref)
    return {name: case(result / name, h, ref) for name in names}


def report(folder, check, archive_only=False):
    by_name = {}
    for label, names in GROUPS.items():
        by_name.update(batch(folder / label, names, check, archive_only))
    if check or archive_only:

        def files(label):
            return {
                p: h
                for h, p in (
                    line.split("  ", 1)
                    for line in (folder / label / "kit.sha256").read_text().splitlines()
                )
            }

        f, r = files("first"), files("second")
        assert f.keys() == r.keys() and {k for k in f if f[k] != r[k]} == {
            "cluster/isolated.sh"
        }
    return {
        f"{v}-{pattern}": by_name[f"{v}-{pattern}"]
        for pattern in ("gap", "pair")
        for v in ("one", "fixed", "d262", "d263", "change")
    }


def describe(cases):
    for k, x in cases.items():
        c = x["recovery"]["c"]
        print(
            k,
            x["lent"],
            x["updates_28s"],
            x["samples_s"],
            x["ordinary"]["b"]["wait_s"],
            c["path"],
            c["public_wait_s"],
            c["gap_s"],
            x["recovery"]["a"]["gap_s"],
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", nargs="?", type=Path, default=ROOT.parent / "outputs/CCLD-Q34"
    )
    parser.add_argument("--check-sources", action="store_true")
    parser.add_argument("--check-archive", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    trials = report(args.folder, args.check_sources, args.check_archive)
    describe(trials)
    path = ROOT / "results/q34.json"
    content = json.dumps(trials, indent=2) + "\n"
    if args.write:
        path.write_text(content)
    assert path.read_text() == content
