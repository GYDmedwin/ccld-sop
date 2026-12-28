"""Rebuild useful training, CM ownership and Slurm deliveries from independent receipts."""

from pathlib import Path
import argparse, json
from statistics import mean
from experiments.q32.verify import (
    ROOT,
    get,
    rows,
    find,
    only,
    slog,
    check_first_update,
    check_steps,
    compare_telemetry,
    check_receipt,
    check_inventory,
    calibration,
    ordinary,
    reference,
    target,
    seconds,
)
from experiments.q33.package import cases, extend

ROUNDS = {"forward": cases, "reverse": [k + "-r" for k in reversed(cases)]}
SPARES = {"v0007", "v0008"}


def recovery(d, events, begin, cfg, control, *, spares=SPARES):
    k = d.name
    state = get(d / "state.json")
    pre = state["committed"]
    job = state["job"]
    loss = state["hosts"][1]
    interrupt = target(events, "interrupt", k)["mono"]
    (injection,) = [x for x in find(events, "inject") if x["node"] == loss]
    assert injection["pid"] == state["pids"]["1"]
    assert interrupt >= begin + cfg["faults"][k] * 1_000_000
    (alarm,) = [x for x in rows(d / "watch/watch.jsonl") if x["kind"] == "H1"]
    assert alarm["parallel_domain"] == "DP" and alarm["global_roots"] == [1]
    assert alarm["comm_hash"] == state["comm_hash"] and alarm["op_count"] == pre + 1
    plan = get(d / "plan.json")
    cm = get(d / "cm-plan.json")
    cap = rows(d / "capacity.jsonl")
    owner = rows(d / "standby.jsonl")
    reg = only(owner, "register")
    assert reg["active"] == state["hosts"] and reg["minimum"] == 1
    assert bool(reg["spare"]) == cfg["private"][k]
    assert reg["lendable"] == state["lendable"] == bool(cfg["allow"] and reg["spare"])
    assert reg["owned"] == sorted(
        reg["active"] + ([reg["spare"]] if reg["spare"] else [])
    )
    private = bool(reg["spare"] and not find(owner, "consent"))
    assert [x["event"] for x in cap] == (
        ["local"] if private else ["submit", "readback"]
    ) + ["activate", "resumed", "verified"]
    request = cap[0]["request"]
    assert request["minimum"] == int(not private) and request["target"] == 1
    assert request["job_id"] == plan["job"] == job and request["update"] == pre
    assert request["attempt"] == plan["attempt"] == state["attempt"]
    assert request["epoch"] == state["epoch"] == 0
    assert plan == only(cap, "activate")["plan"] and plan["mode"] == "replace"
    assert plan["request"] == request["request_id"] and plan["replay"] == pre + 1
    assert plan["failed"] == 1 and plan["members"] == [0, 1, 2]
    host = plan["rank_to_host"]["1"]
    assert host in spares
    active = state["hosts"].copy()
    active[1] = host
    assert plan["rank_to_host"] == {str(i): h for i, h in enumerate(active)}
    assert (
        cm["action"] == "REPLACE" and cm["target"] == active and cm["from_step"] == pre
    )
    check_inventory(d, active)
    dispatch = cap[0] if private else cap[1]
    receipt = dispatch["receipt"]
    assert receipt["allocation"] == sorted(active)
    assert (
        receipt["job_receipt"]["JobId"] == job
        and receipt["job_receipt"]["Restarts"] == "0"
    )
    replies = [x for x in slog(control, "SOP_ASYNC decision ") if x["job"] == job]
    confirmations = [
        x for x in slog(control, "SOP_ASYNC standby ") if x["owner"] == job
    ]
    assert all(
        x["version"] == reg["version"] and x["node"] == (reg["spare"] or "none")
        for x in confirmations
    )
    assert [x["action"] for x in confirmations] == ["REGISTERED"] + (
        ["LOCAL"] if private else ["YIELD", "CONSENT"] if reg["lendable"] else []
    )
    if private:
        assert (
            receipt["local"]
            and receipt["new_host"] == host == reg["spare"]
            and not replies
        )
        assert cap[-1]["reply"] == f'LOCAL:{reg["version"]}:{host}'
        assert (
            receipt["version"] == reg["version"]
            and receipt["request"] == plan["request"]
        )
    else:
        check_receipt(receipt, request, host)
        assert [x["status"] for x in replies] == [
            "QUEUED",
            "OFFER",
            "DELIVERED",
            "VERIFIED",
        ]
        assert all(x["request"] == plan["request"] for x in replies)
        assert all(x["node"] == host for x in replies[1:])
        assert cap[-1]["reply"] == f'VERIFIED:{plan["request"]}:{host}'
        assert any(
            x["owner"] == job and x["donor"] == receipt["donor"] and x["node"] == host
            for x in slog(control, "SOP_ASYNC merged ")
        )
    assert (
        check_first_update(state, plan, get(d / "first_commit.json"))
        == only(cap, "resumed")["proof"]
        == cap[-1]["first"]
    )
    clocks = check_steps(d, plan["members"], state, plan)
    post = len(clocks) + 3 - pre
    assert compare_telemetry(d, 0, plan["members"], pre) == 3 * pre
    assert compare_telemetry(d, 1, plan["members"], post) == 3 * post
    last, first = clocks[pre - 4 : pre - 2]
    submit = cap[0]["mono"]
    grant = dispatch["mono"]
    assert (
        last
        < injection["mono"]
        < submit
        <= grant
        < first
        <= only(cap, "resumed")["mono"]
    )
    assert (
        interrupt < injection["mono"] and grant < only(cap, "activate")["mono"] < first
    )
    return clocks, dict(
        node=host,
        path="local" if private else "pool",
        before_s=seconds(last - begin),
        interrupt_s=seconds(interrupt - begin),
        exit_s=seconds(injection["mono"] - begin),
        request_s=None if private else seconds(submit - begin),
        readback_s=seconds(grant - begin),
        public_wait_s=None if private else seconds(grant - submit),
        first_s=seconds(first - begin),
        gap_s=seconds(first - last),
        after_updates=post,
    )


def health(events, control, ids, cfg):
    initial, final = find(events, "snapshot")
    assert initial["phase"] == "initial" and final["phase"] == "final"
    assert len(initial["nodes"]) == len(final["nodes"]) == 13
    assert set(final["jobs"]) == set(ids)
    for k, j in final["jobs"].items():
        r = target(events, "finished", k)["receipt"]
        assert j["JobState"] == "COMPLETED" and r["JobState"] == "RUNNING"
        assert j["JobId"] == ids[k] == r["JobId"] and j["Restarts"] == "0"
        assert j["NodeList"] == r["NodeList"] and j["StartTime"] == r["StartTime"]
        if k in initial["jobs"]:
            assert initial["jobs"][k]["StartTime"] == j["StartTime"]
    for n in final["nodes"]:
        assert final["nodes"][n] == (
            ["IDLE", "gpu:0", "SOP2/READY/0"]
            if n in SPARES
            else ["DOWN" if n in ("v0002", "v0005") else "IDLE", "gpu:0", None]
        )
    states = slog(control, "SOP_ASYNC state ")
    assert {x["node"] for x in states} == SPARES
    paths = {}
    for n in sorted(SPARES):
        key = "c" if n == "v0007" else "a"
        dedicated = cfg["private"][key]
        assert initial["nodes"][n] == (
            ["ALLOCATED", "gpu:8", "SOP2/IN_USE/" + ids[key]]
            if dedicated
            else ["IDLE", "gpu:0", "SOP2/READY/0"]
        )
        prev = "NORMAL"
        path = []
        for x in states:
            if x["node"] != n:
                continue
            assert x["before"] == prev
            now = x["after"]
            if now in ("LENT", "LEASED"):
                assert prev == "READY"
            if now == "READY":
                assert prev == "CHECKING" and x["reason"] == "PASS"
            if now == "SUSPECT":
                assert prev in ("LENT", "VERIFIED", "IN_USE")
            if now == "CHECKING":
                assert prev in ("NORMAL", "SUSPECT", "QUARANTINED")
            if now == "QUARANTINED":
                assert prev == "CHECKING" and x["reason"] == "FAIL"
            if x["reason"] == "dedicated":
                assert dedicated and x["owner"] == ids[key]
            path.append(now)
            prev = now
        assert prev == "READY"
        checks = [x for x in find(events, "check") if x["node"] == n]
        tests = [x for x in find(events, "test") if x["node"] == n]
        assert path.count("SUSPECT") == sum(x["result"] == "PASS" for x in tests)
        assert [
            x["reason"]
            for x in states
            if x["node"] == n and x["reason"] in ("PASS", "FAIL")
        ] == ([] if dedicated else ["PASS"]) + [x["result"] for x in tests]
        for start, end in zip(checks, tests, strict=True):
            assert start["native"] == end["native"] == "IDLE" and start[
                "gres"
            ].startswith("gpu:0")
            assert end["mono"] - start["mono"] >= 700_000_000
        paths[n] = path
    assert sum(x["result"] == "FAIL" for x in find(events, "test")) == int(
        cfg["fail_once"]
    )
    for k in cfg["arrivals"]:
        run = target(events, "ordinary_start", k)
        finish = target(events, "finished", k)["mono"]
        n = run["receipt"]["NodeList"]
        (grant,) = [x for x in states if x["after"] == "LENT" and x["owner"] == ids[k]]
        assert grant["node"] == n
        checks = [x["mono"] for x in find(events, "check") if x["node"] == n]
        assert any(t > finish for t in checks)
        assert not any(run["mono"] < t < finish for t in checks)
    comparisons = slog(control, "SOP_ASYNC compare ")
    assert len(comparisons) == 2
    assert {x["winner"] for x in comparisons} == {ids[k] for k in cfg["arrivals"]}
    for x in comparisons:
        assert x["winner"] == x["ordinary"] and int(x["ready"]) > int(x["guard"])
        assert int(x["work"]) > 0 and int(x["gain"]) == 0
    return dict(
        returns=sum(x.count("SUSPECT") for x in paths.values()),
        checks=len(find(events, "check")),
        failures=sum(x.count("QUARANTINED") for x in paths.values()),
    )


def check_loan(d, control, events, begin, ids, clocks, jobs, normal):
    owner = rows(d / "c/standby.jsonl")
    reg = only(owner, "register")
    consent = only(owner, "consent")
    release = only(owner, "released")
    (loan,) = slog(control, "SOP_ASYNC loan ")
    (settled,) = slog(control, "SOP_ASYNC settle ")
    assert (
        reg["version"]
        == consent["version"]
        == release["version"]
        == loan["version"]
        == settled["version"]
    )
    assert (
        reg["spare"]
        == consent["node"]
        == release["node"]
        == loan["node"]
        == settled["borrowed"]
        == normal["b"]["node"]
    )
    assert ids["b"] == loan["borrower"] == consent["peer"] == release["peer"]
    assert ids["c"] == loan["owner"] == settled["owner"] == release["kept"]["JobId"]
    assert (
        release["kept"]["NumNodes"] == "3"
        and release["kept"]["NodeList"] == "v[0004-0006]"
    )
    lead, follow = sorted(jobs, key=lambda k: jobs[k]["request_s"])
    assert settled["replacement"] == jobs["c"]["node"]
    assert jobs[lead]["node"] != reg["spare"]
    assert settled["request"] == get(d / "c/plan.json")["request"]
    assert normal["b"]["node"] == jobs[follow]["node"]
    (allow,) = [
        x for x in slog(control, "SOP_ASYNC compare ") if x["winner"] == ids["b"]
    ]
    assert (
        allow["guard"] == "1"
        and allow["ready"] == "2"
        and allow["node"] == reg["spare"]
    )
    (grant_row,) = [x for x in slog(control, "SOP_ASYNC lend ") if x["job"] == ids["b"]]
    assert grant_row["node"] == loan["node"] and grant_row["ms"] == allow["ms"]
    assert int(allow["ms"]) <= int(loan["ms"])
    started = target(events, "ordinary_start", "b")["mono"]
    assert int(loan["ms"]) * 1_000_000 <= started
    finished = target(events, "finished", "b")["mono"]
    submit = only(rows(d / "c/capacity.jsonl"), "submit")["mono"]
    grant = only(rows(d / "c/capacity.jsonl"), "readback")["mono"]
    checks = [x for x in find(events, "test") if x["node"] == reg["spare"]]
    assert reg["mono"] < consent["mono"] < release["mono"] < checks[0]["mono"] < started
    assert checks[0]["result"] == "PASS"
    pre = get(d / "c/state.json")["committed"]
    last, first = clocks["c"][pre - 4 : pre - 2]
    assert started < clocks["b"][0] < last < submit < grant
    if lead == "c":
        assert grant < clocks["b"][-1] < finished
    assert any(submit < t < grant for t in clocks["b"])
    again = next(
        x["mono"] for x in checks if x["result"] == "PASS" and x["mono"] > finished
    )
    first_job = rows(d / lead / "capacity.jsonl")
    follower = rows(d / follow / "capacity.jsonl")
    assert (
        only(first_job, "readback")["mono"]
        < clocks["b"][-1]
        < finished
        < again
        < only(follower, "readback")["mono"]
    )
    if get(d / "provision.json")["fail_once"]:
        assert only(follower, "submit")["mono"] < finished < checks[1]["mono"] < again
        assert checks[1]["result"] == "FAIL"
    return dict(
        consent_s=seconds(consent["mono"] - begin),
        release_s=seconds(release["mono"] - begin),
        pass_s=seconds(checks[0]["mono"] - begin),
        loan_s=seconds(int(loan["ms"]) * 1_000_000 - begin),
        b_updates_during_c_gap=sum(last < t < first for t in clocks["b"]),
        b_updates_after_readback=sum(t > grant for t in clocks["b"]),
        b_updates_after_resume=sum(t > first for t in clocks["b"]),
        b_complete_s=seconds(finished - begin),
        failed_check_s=next(
            (seconds(x["mono"] - begin) for x in checks if x["result"] == "FAIL"), None
        ),
        b_eligible_again_s=seconds(again - begin),
    )


def case(d, hist, ref):
    cfg = get(d / "provision.json")
    mode = d.name.split("-")[0]
    assert cfg["scene"] == d.name and cfg["window_ms"] == 28000
    assert cfg["private"] == dict(a=mode == "dedicated", c=mode != "public")
    assert cfg["allow"] == (mode in {"lend", "burst"}) and cfg["fail_once"] == (
        mode == "burst"
    )
    assert cfg["arrivals"] == dict(b=[350, 114], d=[9600, 40])
    assert cfg["faults"] == (
        dict(a=8100, c=10400)
        if d.name == "burst-r"
        else dict(c=8100, a=10400 if mode == "burst" else 18500)
    )
    return audited_case(d, hist, ref, cfg, expect_loan=cfg["allow"])


def ordinary_runs(d, hist, ref, cfg, events, begin, ids, clocks):
    normal = {}
    for key, (at, cap) in cfg["arrivals"].items():
        ts = clocks[key] = ordinary(d / key, ref)
        assert len(ts) == cap
        ids[key] = get(d / key / "demand.json")["job"]
        request = target(events, "arrival", key)["mono"]
        queued = target(events, "queued", key)["receipt"]
        run = target(events, "ordinary_start", key)
        assert queued["JobState"] == "PENDING" and queued["JobId"] == ids[key]
        assert (
            queued["Comment"] == f'WORK5:{hist["ordinary_us"]}:{hist["boot_ms"]}:{cap}'
        )
        assert (
            run["receipt"]["JobState"] == "RUNNING"
            and run["receipt"]["JobId"] == ids[key]
        )
        assert (
            begin + at * 1_000_000
            <= request
            < run["mono"]
            < ts[0]
            < ts[-1]
            < target(events, "finished", key)["mono"]
        )
        normal[key] = dict(
            node=run["receipt"]["NodeList"],
            arrival_s=seconds(request - begin),
            start_s=seconds(run["mono"] - begin),
            wait_s=seconds(run["mono"] - request),
            first_s=seconds(ts[0] - begin),
            last_s=seconds(ts[-1] - begin),
            steps=len(ts),
        )
    return normal


def audited_case(d, hist, ref, cfg, *, expect_loan):
    events = rows(d / "events.jsonl")
    control = (d / "controller.log").read_text()
    assert only(events, "begin")
    w = get(d / "window.json")
    begin = w["start_ns"]
    end = w["measure_ns"]
    assert end - begin == 28_000_000_000
    clocks, jobs, ids, normal = {}, {}, {}, {}
    for key in ("a", "c"):
        assert get(d / key / "window.json") == dict(start_ns=begin, end_ns=end)
        ids[key] = get(d / key / "allocation.json")["job"]
        clocks[key], jobs[key] = recovery(d / key, events, begin, cfg, control)
    assert jobs["a"]["node"] != jobs["c"]["node"]
    normal = ordinary_runs(d, hist, ref, cfg, events, begin, ids, clocks)
    assert all(
        ts == sorted(set(ts)) and begin < ts[0] < ts[-1] < w["end_ns"]
        for ts in clocks.values()
    )
    status = health(events, control, ids, cfg)
    if expect_loan:
        loan = check_loan(d, control, events, begin, ids, clocks, jobs, normal)
    else:
        assert not slog(control, "SOP_ASYNC loan ") and not slog(
            control, "SOP_ASYNC settle "
        )
        assert not any(find(rows(d / k / "standby.jsonl"), "consent") for k in jobs)
        loan = None
    counts = {k: sum(t <= end for t in ts) for k, ts in clocks.items()}
    tail = max(ts[-1] for ts in clocks.values()) - begin
    return dict(
        scene=d.name,
        recovery=jobs,
        ordinary=normal,
        loan=loan,
        health=status,
        updates_28s=counts,
        valid_28s=sum(counts.values()),
        samples_s=round(sum(counts.values()) * 6 / 28, 3),
        total_updates=sum(map(len, clocks.values())),
        last_commit_s=seconds(tail),
        samples_s_to_last=round(sum(map(len, clocks.values())) * 6e9 / tail, 3),
    )


def audited_group(p, names, check, extension, archive_only=False):
    log = (p / "control.log").read_text()
    assert all(
        x in log
        for x in (
            "RESERVE_OK",
            "PARENT_STILL_RUNNING",
            "STEP_EXIT=0",
            "CHECKED_IDLE_TWICE",
        )
    )
    assert (p / "accounting.txt").read_text().strip().startswith("COMPLETED|")
    result = p / "result"
    if check or archive_only:
        from experiments.q31.verify import check_sources
        import tarfile

        with tarfile.open(p / "inputs.tgz") as src:
            assert (
                src.extractfile("kit.sha256").read() == (p / "kit.sha256").read_bytes()
            )
        check_sources(
            result,
            customize=lambda kit: extension(kit, names),
            archive_only=archive_only,
        )
        for line in (result / "versions.txt").read_text().splitlines():
            digest, filename = line.split("  ", 1)
            if "/cm/hcu-training-reliability/" in filename:
                assert (
                    f'{digest}  {filename.split("/cm/")[1]}'
                    in (p / "kit.sha256").read_text().splitlines()
                )
    return result


def report(folder, check, archive_only=False):
    trials = {}
    ref = reference(0)
    for group, names in ROUNDS.items():
        result = audited_group(folder / group, names, check, extend, archive_only)
        hist = calibration(result / "calibrate", ref)
        for name in names:
            trials[name] = case(result / name, hist, ref)
    if check:
        # The operational code is identical. Only the order and injection files differ.
        def manifest(group):
            return {
                k: h
                for h, k in [
                    line.split("  ", 1)
                    for line in (folder / group / "kit.sha256").read_text().splitlines()
                ]
            }

        f, r = manifest("forward"), manifest("reverse")
        assert f.keys() == r.keys()
        assert {k for k in f if f[k] != r[k]} == {
            "cluster/isolated.sh",
            "cluster/config.py",
        }
    paired = {}
    for mode in cases[:4]:
        runs = [trials[mode], trials[mode + "-r"]]

        def avg(f):
            return round(mean(f(x) for x in runs), 3)

        paired[mode] = dict(
            updates=avg(lambda x: x["valid_28s"]),
            samples_s=avg(lambda x: x["valid_28s"] * 6 / 28),
            rigid_updates=avg(lambda x: sum(x["updates_28s"][k] for k in ("a", "c"))),
            normal_updates=avg(lambda x: sum(x["updates_28s"][k] for k in ("b", "d"))),
            a_gap_s=avg(lambda x: x["recovery"]["a"]["gap_s"]),
            c_gap_s=avg(lambda x: x["recovery"]["c"]["gap_s"]),
            b_wait_s=avg(lambda x: x["ordinary"]["b"]["wait_s"]),
            d_wait_s=avg(lambda x: x["ordinary"]["d"]["wait_s"]),
            last_commit_s=avg(lambda x: x["last_commit_s"]),
            samples_s_to_last=avg(lambda x: x["samples_s_to_last"]),
        )
    change = {
        k: round(100 * (paired["lend"]["updates"] / paired[k]["updates"] - 1), 2)
        for k in cases[:3]
    }
    return dict(averages=paired, lend_vs_pct=change, trials=trials)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", nargs="?", type=Path, default=ROOT.parent / "outputs/CCLD-Q33"
    )
    parser.add_argument("--check-sources", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check-archive", action="store_true")
    args = parser.parse_args()
    out = report(
        args.folder, args.check_sources, args.check_archive and not args.check_sources
    )
    path = ROOT / "results/q33.json"
    text = json.dumps(out, indent=2) + "\n"
    if args.write:
        path.write_text(text)
    assert text == path.read_text()
    print(json.dumps({k: out[k] for k in ("averages", "lend_vs_pct")}, indent=2))
