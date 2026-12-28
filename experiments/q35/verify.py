"""Independently audit training, CM receipts, Slurm transitions and every online update."""

import argparse
import json
from pathlib import Path
from statistics import mean
from collections import Counter

from adapters.metastack.pressure import DemandWindow
from experiments.q33.verify import (
    ROOT,
    audited_group,
    calibration,
    get,
    rows,
    find,
    only,
    target,
    seconds,
    slog,
    health,
    recovery,
    reference,
    ordinary_runs,
)
from experiments.q34.backtest import quantile
from experiments.q35.config import MODES, WAVES, WIDTH, workload
from experiments.q35.package import extend
from experiments.q35.replay import diagnostic

MS = 1_000_000


def stream(control, *, expected=2 * len(WAVES), unserved=0):
    """Replay the actual order of operations. Equal times keep controller order."""
    window = DemandWindow(WIDTH)
    used = set()
    versions = []
    changes = []
    passing = None
    for line in control.splitlines():
        if "SOP_ASYNC " not in line:
            continue
        what = line.split("SOP_ASYNC ")[1].split()[0]
        (r,) = slog(line, f"SOP_ASYNC {what} ")
        if what == "state":
            passing = (
                r["node"] if r["reason"] == "PASS" and r["after"] == "READY" else None
            )
        if what == "stock":
            ready, floor = int(r["ready"]), int(r["guard"])
            assert int(r["spare"]) == max(0, ready - floor)
            assert int(r["short"]) == max(0, floor - ready)
        assert what != "reject"
        if what not in ("demand", "refill", "pressure", "unserved"):
            continue
        tick = int(r["ms"])
        if what == "pressure":
            bins = window.histogram(tick)
            n = sum(bins)
            k = quantile(bins)
            assert int(r["rev"]) == len(versions) + 1
            assert r["hist"] == "live" and int(r["goal"]) == 9900
            assert (
                int(r["samples"]) == n and int(r["rank"]) == (9900 * n + 9999) // 10000
            )
            assert int(r["target"]) == k
            versions.append((tick, bins, k))
            continue
        identity = (r["job"], r["request"])
        if what == "demand":
            assert identity not in used
            used.add(identity)
            assert window.need(tick, identity) == int(r["depth"])
        elif what == "refill":
            assert passing == r["node"] and r["node"] != "none"
            passing = None
            window.restore(tick, identity)
        else:
            assert r["node"] == "none"
            window.restore(tick, identity)
        assert int(r["active"]) == len(window.active)
        changes.append((what, identity))
    assert not window.active
    assert len(used) == expected and len(changes) == 2 * len(used)
    assert sum(k == "unserved" for k, _ in changes) == unserved
    return versions


def receipt(d, key, job, events, control, begin, *, retained=None):
    """A restore must close the job's consumed node after its native release."""
    cap = rows(d / key / "capacity.jsonl")
    req = cap[0]["request"]
    ident = (req["job_id"], req["request_id"])

    def match(what):
        (r,) = [
            x
            for x in slog(control, f"SOP_ASYNC {what} ")
            if (x["job"], x["request"]) == ident
        ]
        return r

    take = match("demand")
    close = match("refill")
    start, end = int(take["ms"]), int(close["ms"])
    assert (start + 1) * MS > begin and start * MS < only(cap, "activate")["mono"]
    assert (end + 1) * MS > target(events, "finished", key)["mono"] > cap[-1]["mono"]
    assert int(close["age_ms"]) == end - start and close["node"] == job["node"]
    tests = [
        t
        for t in find(events, "test")
        if t["node"] == job["node"]
        and t["mono"] > target(events, "finished", key)["mono"]
    ]
    assert tests[0]["result"] == "PASS" and tests[0]["mono"] < (end + 1) * MS
    if job["path"] == "local":
        assert take["node"] == job["node"] and start * MS <= cap[0]["mono"]
        wait = 0
        waited = False
    else:
        assert take["node"] == "none" and cap[0]["mono"] < (start + 1) * MS
        assert start * MS <= only(cap, "readback")["mono"]
        assert match("need")["nodes"] == (
            retained or ("v[0001,0003]" if key == "a" else "v[0004,0006]")
        )
        (offer,) = [
            x
            for x in slog(control, "SOP_ASYNC decision ")
            if x["request"] == ident[1]
            and x["job"] == ident[0]
            and x["status"] == "OFFER"
        ]
        wait = int(offer["elapsed_ms"])
        after = control.split(f"request={ident[1]} status=QUEUED ", 1)[1]
        interval = after.split(f"request={ident[1]} status=OFFER ", 1)[0]
        waited = any(x["after"] == "READY" for x in slog(interval, "SOP_ASYNC state "))
    job.update(
        job=ident[0],
        request=ident[1],
        demand_s=seconds(start * MS - begin),
        depth=int(take["depth"]),
        refill_s=seconds(end * MS - begin),
        missing_ms=end - start,
        offer_wait_ms=wait,
        waited_for_refill=waited,
    )


def consent(d, control, events, ids, jobs, normal, begin):
    """Tie an early loan to CM consent. B may finish either side of C's fault."""
    reg = rows(d / "c/standby.jsonl")
    loans = slog(control, "SOP_ASYNC loan ")
    settlements = slog(control, "SOP_ASYNC settle ")
    if not loans:
        assert (
            not settlements
            and not find(reg, "consent")
            and jobs["c"]["path"] == "local"
        )
        return None
    (loan,) = loans
    (settled,) = settlements
    owner, yes, released = [only(reg, k) for k in ("register", "consent", "released")]
    assert (
        owner["version"]
        == yes["version"]
        == released["version"]
        == loan["version"]
        == settled["version"]
    )
    assert ids["c"] == loan["owner"] == settled["owner"] == released["kept"]["JobId"]
    assert ids["b"] == loan["borrower"] == yes["peer"] == released["peer"]
    assert (
        owner["spare"]
        == loan["node"]
        == yes["node"]
        == released["node"]
        == normal["b"]["node"]
        == settled["borrowed"]
    )
    assert (
        released["kept"]["NodeList"] == "v[0004-0006]" and jobs["c"]["path"] == "pool"
    )
    assert (settled["replacement"], settled["request"]) == (
        jobs["c"]["node"],
        jobs["c"]["request"],
    )
    (allow,) = [
        x for x in slog(control, "SOP_ASYNC compare ") if x["winner"] == ids["b"]
    ]
    assert (
        allow["node"] == loan["node"]
        and allow["ready"] == "2"
        and allow["guard"] == "1"
    )
    start = target(events, "ordinary_start", "b")["mono"]
    finish = target(events, "finished", "b")["mono"]
    passes = [
        t["mono"]
        for t in find(events, "test")
        if t["result"] == "PASS" and t["node"] == loan["node"]
    ]
    assert yes["mono"] < released["mono"] < passes[0] < (int(loan["ms"]) + 1) * MS
    assert int(loan["ms"]) * MS <= start < finish < passes[1]
    return dict(
        node=loan["node"],
        start_s=seconds(start - begin),
        finish_s=seconds(finish - begin),
        returned_s=seconds(passes[1] - begin),
        settled=settled["replacement"],
    )


def wave(d, hist, ref, mode, versions):
    i = int(d.name[1:])
    cfg = get(d / "provision.json")
    assert cfg == dict(workload(i), start_ms=cfg["start_ms"])
    control = (d / "controller.log").read_text()
    events = rows(d / "events.jsonl")
    w = get(d / "window.json")
    begin, end = w["start_ns"], w["measure_ns"]
    assert end - begin == cfg["window_ms"] * MS
    assert (
        len(slog(control, "SOP_ASYNC demand "))
        == len(slog(control, "SOP_ASYNC refill "))
        == 2
    )
    clocks, jobs, ids = {}, {}, {}
    for k in ("a", "c"):
        duration = cfg["a_end_ms" if k == "a" else "window_ms"]
        assert get(d / k / "window.json") == dict(
            start_ns=begin, end_ns=begin + duration * MS
        )
        ids[k] = get(d / k / "allocation.json")["job"]
        clocks[k], jobs[k] = recovery(d / k, events, begin, cfg, control)
        receipt(d, k, jobs[k], events, control, begin)
    # Compare the intended pattern with actual demand timestamps, independently
    # of the injector's lead time and any queue delay.
    assert jobs["a"]["demand_s"] < jobs["c"]["demand_s"]
    overlap = jobs["c"]["demand_s"] < jobs["a"]["refill_s"]
    assert overlap == (WAVES[i] == "pair")
    assert jobs["a"]["depth"] == 1 and jobs["c"]["depth"] == 1 + int(overlap)
    normal = ordinary_runs(d, hist, ref, cfg, events, begin, ids, clocks)
    assert all(
        t == sorted(set(t)) and begin < t[0] < t[-1] < w["end_ns"]
        for t in clocks.values()
    )
    status = health(events, control, ids, cfg)
    loan = consent(d, control, events, ids, jobs, normal, begin)
    # Both ordinary returns and the release leading to a loan require
    # testing, but neither closes the replacement job's earlier consumption.
    returns = Counter(
        x["before"]
        for x in slog(control, "SOP_ASYNC state ")
        if x["after"] == "SUSPECT"
    )
    assert returns == Counter(VERIFIED=2, LENT=2, IN_USE=int(bool(loan)))
    assert status["returns"] == sum(returns.values())
    # Estimate at arrival of the first ordinary job, before any fault in this wave.
    mark = target(events, "arrival", "b")["mono"] // MS
    prior = [v for v in versions if v[0] <= mark]
    bins, k = prior[-1][1:] if prior else ([0], 128)
    target_k = MODES[mode] or min(2, k)
    counts = {k: sum(x <= end for x in seq) for k, seq in clocks.items()}
    if i < len(WAVES) - 1:
        boundary = get(d / "boundary.json")
        assert boundary["mono"] > only(events, "done")["mono"]
        assert boundary["repaired"] == ["v0002", "v0005"]
    return dict(
        wave=i,
        pattern=WAVES[i],
        begin_ns=begin,
        done_ns=only(events, "done")["mono"],
        ids=ids,
        prior_histogram=bins,
        reserve=target_k,
        loan=loan,
        health=status,
        recovery=jobs,
        ordinary=normal,
        updates=counts,
        all_updates=sum(map(len, clocks.values())),
        samples_s=round(sum(counts.values()) * 6000 / cfg["window_ms"], 3),
    )


def summary(waves):
    mandatory = [j for x in waves for j in x["recovery"].values()]
    counts = {k: sum(x["updates"][k] for x in waves) for k in "abcd"}
    total = sum(x["all_updates"] for x in waves)
    elapsed = waves[-1]["done_ns"] - waves[0]["begin_ns"]
    measured = len(waves) * 30
    return dict(
        protected=[x["reserve"] for x in waves],
        loans=[int(bool(x["loan"])) for x in waves],
        by_pattern={
            phase: dict(
                waves=len(group),
                samples_s=round(mean(x["samples_s"] for x in group), 3),
                c_gap_s=round(mean(x["recovery"]["c"]["gap_s"] for x in group), 3),
            )
            for phase in dict.fromkeys(WAVES)
            if (group := [x for x in waves if x["pattern"] == phase])
        },
        hard=len(mandatory),
        local=sum(j["path"] == "local" for j in mandatory),
        waited=sum(j["waited_for_refill"] for j in mandatory),
        max_offer_wait_ms=max(j["offer_wait_ms"] for j in mandatory),
        mean_c_gap_s=round(mean(x["recovery"]["c"]["gap_s"] for x in waves), 3),
        mean_b_wait_s=round(mean(x["ordinary"]["b"]["wait_s"] for x in waves), 3),
        updates=counts,
        total_in_window=sum(counts.values()),
        hard_sps=round((counts["a"] + counts["c"]) * 6 / measured, 3),
        ordinary_sps=round((counts["b"] + counts["d"]) * 6 / measured, 3),
        samples_s=round(sum(counts.values()) * 6 / measured, 3),
        all_updates=total,
        elapsed_s=seconds(elapsed),
        full_samples_s=round(total * 6e9 / elapsed, 3),
        normal_total=sum(j["steps"] for x in waves for j in x["ordinary"].values()),
    )


def batch(folder, mode, check=False, archive=False, *, location=None):
    result = audited_group(folder / (location or mode), [mode], check, extend, archive)
    ref = reference(0)
    hist = calibration(result / "calibrate", ref)
    d = result / mode
    lines = [s.split() for s in (d / "sequence").read_text().splitlines()]
    assert len({x[3] for x in lines}) == 1
    assert [x[:3] for x in lines] == [
        ["WAVE", mode, f"w{i}"] for i in range(len(WAVES))
    ]
    assert (d / "limits").read_text().split() == ["2", str(MODES[mode]), "adaptive"]
    raw = (d / "controller.log").read_text()
    assert slog(raw, "SOP_ASYNC online ") == [
        dict(width=str(WIDTH), fixed=str(MODES[mode]))
    ]
    assert len(slog(raw, "SOP_ASYNC config ")) == 1
    versions = stream(raw)
    waves = []
    for i in range(len(WAVES)):
        f = d / f"w{i}"
        assert (f / "controller.log").read_text() in raw
        x = wave(f, hist, ref, mode, versions)
        assert len(set(x["ids"].values())) == 4
        if waves:
            assert waves[-1]["done_ns"] < x["begin_ns"]
            assert max(map(int, waves[-1]["ids"].values())) < min(
                map(int, x["ids"].values())
            )
        waves.append(x)
    result = dict(summary=summary(waves), waves=waves, ordinary_us=hist["ordinary_us"])
    if mode == "live":
        result["shadow"] = diagnostic(d)
        assert result["shadow"]["actual"]["protected"] == result["summary"]["protected"]
    return result


def report(folder, check=False, archive=False):
    data = {m: batch(folder, m, check, archive) for m in MODES}
    # Control for large differences in CPU speed using the independent
    # pre-run calibration only. This has no effect on the controller.
    baseline = data["two"]["ordinary_us"]
    assert all(
        abs(run["ordinary_us"] - baseline) <= 0.05 * baseline for run in data.values()
    )
    if check or archive:
        manifests = [
            {
                p: h
                for h, p in (
                    line.split("  ", 1)
                    for line in (folder / m / "kit.sha256").read_text().splitlines()
                )
            }
            for m in MODES
        ]
        for other in manifests[1:]:
            assert other.keys() == manifests[0].keys()
            assert {f for f in other if other[f] != manifests[0][f]} == {
                "cluster/isolated.sh",
                "cluster/reuse.sh",
            }
    return data


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folder", nargs="?", type=Path, default=ROOT.parent / "outputs/CCLD-Q35"
    )
    p.add_argument("--check-sources", action="store_true")
    p.add_argument("--check-archive", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    data = report(args.folder, args.check_sources, args.check_archive)
    initial = batch(
        args.folder, "live", args.check_sources, args.check_archive, location="initial"
    )
    assert (args.folder / "initial/kit.sha256").read_bytes() == (
        args.folder / "live/kit.sha256"
    ).read_bytes()
    initial_json = json.dumps(initial, indent=2) + "\n"
    first = ROOT / "results/q35-initial.json"
    if args.write:
        first.write_text(initial_json)
    assert first.read_text() == initial_json
    print("Initial independent calibration", initial["ordinary_us"])
    for mode, x in data.items():
        print(mode, x["summary"])
    content = json.dumps(data, indent=2) + "\n"
    path = ROOT / "results/q35.json"
    if args.write:
        path.write_text(content)
    assert path.read_text() == content
