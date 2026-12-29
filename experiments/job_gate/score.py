"""Audit two-node mixed-parallel runs. All elapsed times use a single host clock."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from statistics import median

from ccld_sop.reroute import request_id
from experiments.hybrid_grant.audit import checked_parent, identities, paired
from experiments.hybrid_grant.paired import _relay
from experiments.one_side.verify import (
    devices,
    hashes,
    injection,
    lines,
    load,
    one,
    proof,
    rate,
    updates,
)


TRIAL = re.compile(r"(legacy|job|deny|hold)([1-9][0-9]*)")
ACTION = {"legacy": "LEGACY", "job": "REROUTE", "deny": "WAIT", "hold": "WAIT"}
FAILED = {8, 12}  # The harness interrupts private QPs on rail 0 of node 1.
# This pilot predated correlation of the site operation ID with the Job request.
UNBOUND_IMPACT = "6a07edf148489c6fdfa1a6fc8fa60cfb80e2a07ec46856143682bf95fd2ed979"
STAMPS = (
    "boundary_start",
    "observation_done",
    "collected",
    "job_returned",
    "authorized",
    "applied",
)


def digest(value):
    return hashlib.sha256(json.dumps(value, allow_nan=False).encode()).hexdigest()


def outer(folder, runs):
    """Bind all attempts to a completed two-node step and its idle-device probes."""
    control = (folder / "control.log").read_text()
    log = (folder / "job.log").read_text()
    step = (folder / "step.id").read_text().strip()
    probe = (folder / "check.id").read_text().strip()
    (job,) = {r["attempt"].split(".")[0] for r in runs}
    (hosts,) = {r["hosts"] for r in runs}
    parent = checked_parent(control, job)
    assert step != probe and f"{job}.{probe}|gate-check|COMPLETED|0:0" in control
    assert (folder / "outer.exit").read_text().strip() == "0" and "STEP_EXIT=0" in control
    acct = (folder / "accounting.txt").read_text().strip().split("|")
    assert acct[:2] == [f"{job}.{step}", "COMPLETED"] and acct[4] == "0:0"
    assert {"gres/dcu=16", "node=2"} <= set(acct[3].split(","))
    gpu_list = "0,1,2,3,4,5,6,7"
    vram = []
    for i, host in enumerate(hosts):
        assert f"{i}: PROBE {probe} {host} {gpu_list}" in control
        assert f"{i}: {i} {host} {gpu_list}" in log and f"{i}: ALL_DONE" in log
        assert control.count(f"{i}: No KFD PIDs currently running!") == 2
        samples = re.findall(rf"^{i}: (\d+(?: +\d+){{7}}) *$", control, re.M)
        assert len(samples) == 2
        vram.extend(int(x) for sample in samples for x in sample.split())
        assert all(f"{i}: shca_{port} 4: ACTIVE" in control for port in range(4))
    for row in runs:
        assert row["attempt"].split(".")[:2] == [job, step]
        assert log.count(f"BEGIN {row['trial']} {row['attempt']} ") == 2
        assert log.count(f"DONE {row['trial']} ") == 2
    return dict(
        batch=folder.name,
        parent=parent,
        step=f"{job}.{step}",
        hosts=hosts,
        max_probe_vram_mb=max(vram),
    )


def decision(path, mode, marks, starts):
    """Only rank 0 and the planner share the clock used for this ordering."""
    top = marks[0]
    log = path / "reroute.jsonl"
    assert {b["action"] for b in marks.values()} == {ACTION[mode]}
    assert all(b["request"] == top["request"] for b in marks.values())
    if mode == "legacy":
        assert not log.exists()
        assert top["collected"] == top["job_returned"] == top["authorized"]
        return None
    (row,) = lines(log)
    report = row["report"]
    meta = load(path / "manifest.json")
    assert row["request"] == top["request"] == request_id(report)
    assert row["action"] == top["action"] and row["reason"]
    assert all(report[k] == meta[k] for k in ("job", "attempt", "epoch"))
    assert row["planner_pid"] > 0 and row["planner_pid"] not in {starts[r]["pid"] for r in range(8)}
    assert top["collected"] <= row["received_ns"] <= row["decided_ns"] <= top["job_returned"]
    assert 0 < row["decision_ns"] <= row["decided_ns"] - row["received_ns"]
    assert 0 < row["progress"] <= report["after"] == 40 and len(report["ranks"]) == 16
    for r, (instance, step, peer, errors, _) in enumerate(report["ranks"]):
        assert instance == starts[r]["instance"] and step == 40
        assert peer == r ^ 8 and errors == marks[r]["qp_errors"]
    assert (path / "hold.json").exists() == (mode == "hold")
    ready = all(x[4] is True for x in report["ranks"])
    if mode == "deny":
        assert not ready and all(report["ranks"][r][4] is None for r in FAILED)
        assert not row["pairs"] and row["reason"] == "missing_safe_path"
    elif mode == "hold":
        blocked = load(path / "hold.json")
        assert all(blocked[k] == meta[k] for k in ("job", "attempt", "epoch"))
        assert blocked["action"] == "HOLD" and blocked["reason"] == "handoff_unknown"
        assert ready and not row["pairs"] and row["reason"] == "job_action_pending"
    else:
        assert ready and sorted(row["pairs"]) == [[8, 0], [12, 4]]
    return row


def delivery(path, marks, workers, held):
    """Check error, command and delivery order on each rank, then join by connection."""
    transfers = defaultdict(dict)
    for r, boundary in marks.items():
        rows = lines(path / f"transport-{r}.jsonl")
        err = r in FAILED
        readbacks = [x for x in rows if x["event"] == "qp_readback"]
        assert {x["tx"] for x in readbacks} == {0, 1}
        assert boundary["qp_errors"] == (2 if err else 0)
        assert all(
            x["pid"] == boundary["worker_pid"]
            and x["rank"] == r
            and x["peer"] == r ^ 8
            and x["status"] == (6 if err else 3)
            and x["posted"] == x["completed"] == 1280
            and boundary["boundary_start"] <= x["mono"] <= boundary["observation_done"]
            for x in readbacks
        )
        changes = [x for x in rows if x["event"] == "boundary_switch"]
        if held:
            assert not changes and not any(x["backup_bytes"] for x in rows)
            assert not any(x["event"] in ("acked", "delivered", "failed", "replay") for x in rows)
            continue
        assert len(changes) == (2 if r % 4 == 0 else 0)
        for change in changes:
            assert boundary["authorized"] <= change["mono"] <= boundary["applied"]
            cid = change["id"]
            assert cid in {x["id"] for x in readbacks if x["tx"] == change["tx"]}
            kind = "acked" if change["tx"] else "delivered"
            (done,) = [
                x
                for x in rows
                if x["id"] == cid and x["event"] == kind and x["seq"] == change["completed"] + 1
            ]
            first = updates(workers[r])[41]
            assert change["mono"] <= first["begin"] <= done["mono"] <= first["mono"]
            assert change["status"] == (6 if err else 3)
            assert done["bytes"] == done["backup_bytes"] > 0 and done["lane"] == 1
            assert done["completed"] == done["seq"] and done["rank"] == r
            assert done["pid"] == change["pid"] == boundary["worker_pid"]
            assert kind not in transfers[cid]
            transfers[cid][kind] = done
    impact = path / "job-impact.jsonl"
    if held:
        assert not impact.exists() or not lines(impact)
        return 0, None, None
    injection(path, 0)  # Also verify the three alternate rails carry payloads.
    assert len(transfers) == 4
    for sides in transfers.values():
        tx, rx = sides["acked"], sides["delivered"]
        assert tx["rank"] == rx["peer"] and rx["rank"] == tx["peer"]
        assert all(tx[k] == rx[k] for k in ("seq", "tag", "bytes"))
    records = lines(impact)
    (operation,) = {x["operation"] for x in records}
    assert re.fullmatch("[0-9a-f]{16}", operation)
    request = marks[0]["request"]
    bound = None
    if request:
        manifest = (path.parent / "inputs.sha256").read_text().splitlines()
        (source,) = [sha for sha, name in map(str.split, manifest) if name == "adapters/impact.py"]
        bound = source != UNBOUND_IMPACT
        if bound:
            assert operation == request[:16], "operation does not match the Job command"
    scope = load(path / "manifest.json")
    assert all(
        x["action"] == "reroute"
        and x["basis"] == 41
        and x["rail"] == 0
        and all(x[k] == scope[k] for k in ("job", "attempt", "epoch"))
        for x in records
    )
    resumed = [x["common"] for x in records if x["result"] == "resumed"]
    assert resumed and all(41 < x <= 96 for x in resumed)
    return len(transfers), resumed[0], bound


def timing(workers, marks, row, end):
    """Use update-to-update spans so step 41 includes the gate before its kernel."""
    a, b, c, d, e, f = (marks[0][key] for key in STAMPS)
    result = dict(
        observe_ms=(b - a) / 1e6,
        gather_ms=(c - b) / 1e6,
        job_roundtrip_ms=(d - c) / 1e6,
        broadcast_ms=(e - d) / 1e6,
        job_and_broadcast_ms=(e - c) / 1e6,
        apply_and_sync_ms=(f - e) / 1e6,
        gather_to_authorization_ms=(e - b) / 1e6,
        boundary_ms=(f - a) / 1e6,
        max_rank_boundary_ms=max(x["applied"] - x["boundary_start"] for x in marks.values()) / 1e6,
        normal_tps=rate(workers, 16, 40),
    )
    if row:
        result.update(
            decision_us=row["decision_ns"] / 1e3,
            report_to_planner_ms=(row["received_ns"] - c) / 1e6,
            reply_ms=(d - row["decided_ns"]) / 1e6,
        )
    if end == 96:
        result.update(
            training_s=max(
                one(w, "complete")["mono"] - updates(w)[1]["begin"] for w in workers.values()
            )
            / 1e9,
            warmed_s=80 * 512 / rate(workers, 16, 96),
            normal_step_ms=512e3 / result["normal_tps"],
            fault_step_ms=512e3 / rate(workers, 40, 41),
            post_tps=rate(workers, 41, 96),
        )
        result["post_loss_pct"] = 100 * (1 - result["post_tps"] / result["normal_tps"])
        result["fault_excess_ms"] = result["fault_step_ms"] - result["normal_step_ms"]
    return result


def trial(path):
    mode, _ = TRIAL.fullmatch(path.name).groups()
    end = 40 if ACTION[mode] == "WAIT" else 96
    hosts = devices(path)
    starts, _ = identities(path)
    workers = proof(path, True)
    paired(path, workers, 1, end)
    _relay(path, workers)
    marks = {r: one(w, "boundary") for r, w in workers.items()}
    final, losses = [], []
    for r, w in workers.items():
        steps, mark = updates(w), marks[r]
        layout = one(w, "layout")
        assert layout["seq"] == 128 and layout["microbatches"] == 2
        assert list(steps) == list(range(1, end + 1))
        assert not any(x["event"] in ("saved", "loaded", "branch") for x in w)
        assert one(w, "finish")["samples"] == end * 4
        assert mark["succeeded"] == (end == 96) and mark["target"] == (end == 96 and r % 4 == 0)
        stamps = [steps[40]["mono"], *(mark[k] for k in STAMPS), mark["mono"]]
        if end == 96:
            stamps += [steps[41]["begin"], steps[96]["mono"], one(w, "complete")["mono"]]
        else:
            assert one(w, "held")["step"] == 40
        assert stamps == sorted(stamps)
        assert mark["worker_pid"] == starts[r]["pid"]
        assert hashes(w, "finish") == hashes(workers[r ^ 8], "finish")
        final.append(hashes(w, "finish"))
        losses.append([x["loss"] for x in steps.values()])
    row = decision(path, mode, marks, starts)
    count, resumed, bound = delivery(path, marks, workers, end == 40)
    return dict(
        batch=path.parents[2].name,
        trial=path.name,
        mode=mode,
        attempt=starts[0]["attempt"],
        hosts=hosts,
        steps=end,
        action=marks[0]["action"],
        reason=row["reason"] if row else None,
        request=marks[0]["request"],
        operation_bound=bound,
        # Omit per-execution worker IDs when comparing the witnesses across runs.
        witness_sha256=digest([x[1:] for x in row["report"]["ranks"]]) if row else None,
        delivered_connections=count,
        resumed_step=resumed,
        metrics=timing(workers, marks, row, end),
        prefix_loss_sha256=digest([x[:40] for x in losses]),
        loss_sha256=digest(losses),
        model_optimizer_sha256=digest(final),
    )


def paired_changes(runs):
    """Contrast only matched, same-step trials. Never treat ranks as replicates."""
    groups = defaultdict(dict)
    for row in runs:
        if row["mode"] in ("job", "legacy"):
            key = (row["batch"], TRIAL.fullmatch(row["trial"])[2])
            groups[key][row["mode"]] = row
    changes = []
    for (batch, pair), group in groups.items():
        if set(group) != {"job", "legacy"}:
            continue
        old, new = group["legacy"], group["job"]
        assert old["hosts"] == new["hosts"]
        assert old["attempt"].rsplit(".", 1)[0] == new["attempt"].rsplit(".", 1)[0]
        a, b = old["metrics"], new["metrics"]
        delta = dict(batch=batch, pair=pair, order=list(group))
        for name in (
            "boundary_ms",
            "normal_step_ms",
            "fault_step_ms",
            "fault_excess_ms",
            "gather_ms",
            "job_and_broadcast_ms",
            "apply_and_sync_ms",
        ):
            delta[name] = b[name] - a[name]
        for name in ("normal_tps", "post_tps", "warmed_s", "training_s"):
            delta[name + "_pct"] = 100 * (b[name] / a[name] - 1)
        changes.append(delta)
    if not changes:
        return {}
    stats = {k: median(d[k] for d in changes) for k in changes[0] if k.endswith(("_ms", "_pct"))}
    return dict(deltas=changes, median=stats)


def score(folders):
    if not __debug__:
        raise RuntimeError("verification requires Python assertions")
    runs = []
    batches, builds = [], set()
    for folder in folders:
        roots = [folder / "result" / f"node-{i}" for i in range(2)]
        names = [
            {p.name for p in root.iterdir() if p.is_dir() and TRIAL.fullmatch(p.name)}
            for root in roots
        ]
        assert names[0] and names[0] == names[1], folder
        signatures = ("build.sha256", "plugin.sha256", "inputs.sha256")
        (build,) = {tuple((root / f).read_text() for f in signatures) for root in roots}
        builds.add(build)
        group = []
        for name in sorted(names[0]):
            try:
                group.append(trial(roots[0] / name))
            except Exception as exc:
                exc.add_note(f"Checking {folder}/{name}")
                raise
        batches.append(outer(folder, group))
        runs.extend(sorted(group, key=lambda row: int(row["attempt"].split(".")[-1])))
    if len(builds) != 1:
        raise ValueError("different builds, run with --separate to inspect each batch")
    assert len({r["attempt"] for r in runs}) == len(runs), "duplicate execution"
    assert len({r["prefix_loss_sha256"] for r in runs}) == 1, "first 40 losses diverged"
    assert len({r["witness_sha256"] for r in runs if r["mode"] in ("job", "hold")}) <= 1
    for n in {r["steps"] for r in runs}:
        for k in ("loss_sha256", "model_optimizer_sha256"):
            assert len({r[k] for r in runs if r["steps"] == n}) == 1, (n, k)
    medians = {}
    for arm in ACTION:
        rows = [r["metrics"] for r in runs if r["mode"] == arm]
        if rows:
            medians[arm] = {k: median(x[k] for x in rows) for k in rows[0]}
    result = dict(
        batches=batches,
        trials=runs,
        matched=paired_changes(runs),
        medians=medians,
        same_build=len(builds) == 1,
        same_hosts=len({r["hosts"] for r in runs}) == 1,
        windows=dict(
            normal="17-40",
            fault="41 (includes control)",
            post="42-96",
            training="first step begin to completion barrier",
            warmed="17-96",
            clock="rank 0 gate phases, maximum of rank-local spans for training",
        ),
    )
    if {"job", "legacy"} <= medians.keys():
        a, b = medians["legacy"], medians["job"]
        result["job_minus_legacy"] = dict(
            boundary_ms=b["boundary_ms"] - a["boundary_ms"],
            gather_to_authorization_ms=b["gather_to_authorization_ms"]
            - a["gather_to_authorization_ms"],
            fault_step_ms=b["fault_step_ms"] - a["fault_step_ms"],
            fault_excess_ms=b["fault_excess_ms"] - a["fault_excess_ms"],
            normal_tps_pct=100 * (b["normal_tps"] / a["normal_tps"] - 1),
            post_tps_pct=100 * (b["post_tps"] / a["post_tps"] - 1),
            training_pct=100 * (b["training_s"] / a["training_s"] - 1),
            warmed_pct=100 * (b["warmed_s"] / a["warmed_s"] - 1),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--separate", action="store_true", help="score each batch independently")
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    out = [score([p]) for p in args.folders] if args.separate else score(args.folders)
    print(json.dumps(out, indent=2, allow_nan=False))
