"""Compare two completed hybrid-grant executions without consulting their forecasts.

All durations are computed within a single outer step on its retained physical
host. Positive savings mean the move finished earlier. Step 41 is the first
impaired update. The two actions diverge after the checkpoint at update 89.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.hybrid_grant import audit
from experiments.one_side.verify import (
    devices,
    hashes,
    lines,
    load,
    one,
    proof,
    rate,
    updates,
)


def _outer(folder, attempt, hosts):
    """Check physical allocation, successful completion and unchanged binaries."""
    job, step = attempt.split(".")
    assert (folder / "step.id").read_text().strip() == step
    assert (folder / "outer.exit").read_text().strip() == "0"
    acct = (folder / "accounting.txt").read_text().strip().split("|")
    assert acct[:2] == [attempt, "COMPLETED"] and acct[4] == "0:0"
    assert {"gres/dcu=24", "node=3"} <= set(acct[3].split(","))
    log = (folder / "control.log").read_text()
    audit.checked_parent(log, job)
    assert (folder / "job.log").read_text().count("ALL_DONE") == 3
    root = folder / "result"
    ledger = lines(root / "node-0/chain.jsonl")
    assert one(ledger, "initial")["map"] == dict(
        zip(hosts, ("v0001", "v0002", "v0003"), strict=True)
    )
    builds = {}
    for name in ("build.sha256", "plugin.sha256"):
        (content,) = {(root / f"node-{i}" / name).read_text() for i in range(3)}
        builds.update(
            {file: digest for digest, file in map(str.split, content.splitlines())}
        )
    return ledger, builds


def _experiment(folder, ledger, hosts, total):
    """Keep a truncated performance control distinct from an autonomous run."""
    log = (folder / "job.log").read_text()
    rows = [e for e in ledger if e["event"] == "experiment"]
    if not rows:
        # Earlier hybrid-grant runs logged QP readbacks but not the pacing flag.
        assert "CONFIG " not in log and "INJECTION " not in log
        return dict(arm="legacy", gap_us=None, policy_budget=None)
    (row,) = rows
    assert row["remaining"] == total - 89
    assert log.count(f'CONFIG {row["remaining"]} {row["arm"]}') == 3
    assert log.count("INJECTION ") == 1 and f"INJECTION {hosts[1]} 0 4000" in log
    return dict(arm=row["arm"], gap_us=4000, policy_budget=row["policy_budget"])


def _layout(worker):
    ephemeral = {"worker_pid", "pid", "ns", "mono"}
    return {k: v for k, v in one(worker, "layout").items() if k not in ephemeral}


def _relay(path, workers, resumed=False):
    """Check peer logs and that switched traffic stayed switched through the last update."""
    peer = path.parents[1] / ("node-2" if resumed else "node-1") / path.name
    steps = len(updates(workers[0]))
    for rank, worker in workers.items():
        layout = _layout(worker)
        (bucket,) = layout["buckets"]
        filename = f"transport-{rank}.jsonl"
        transport = lines(path / filename)
        # Each FP32 bucket uses 32 sends per direction. The resumed allocation
        # has separate short-lived streams for replicating the loaded shards.
        closed = [
            x
            for x in transport
            if x["event"] == "close" and x["completed"] == 32 * steps
        ]
        assert len(closed) == 2 and {x["tx"] for x in closed} == {0, 1}
        rerouted = steps - 40 if not resumed and rank % 4 == 0 else 0
        for x in closed:
            assert x["rank"] == rank and x["peer"] == rank ^ 8
            assert x["pid"] == one(worker, "layout")["pid"]
            assert x["posted"] == x["completed"]
            assert x["primary_bytes"] == 4 * bucket * (steps - rerouted)
            assert x["backup_bytes"] == 4 * bucket * rerouted
        if rank >= 8:
            assert transport == lines(peer / filename)
            assert worker == lines(peer / f"worker-{rank}.jsonl")
            file = f"collective-{rank}.jsonl"
            assert lines(path / file) == lines(peer / file)
    events = list((peer / "events").glob("*.jsonl"))
    assert len(events) == 8
    for f in events:
        for kind in ("events", "steps"):
            assert lines(path / kind / f.name) == lines(peer / kind / f.name)


def _stay(folder, total):
    path = folder / "result/node-0/auto1"
    assert not (path.parent / "resume1").exists()
    assert (folder / "result/selected").read_text().strip() == "stay"
    meta = load(path / "manifest.json")
    assert meta["job"] == "mixed" and meta["resume_step"] is None
    starts, exits = audit.identities(path)
    workers = proof(path, True)
    for rank, w in workers.items():
        assert (
            starts[rank]["observed_ns"]
            < w[0]["ns"]
            < w[-1]["ns"]
            < exits[rank]["observed_ns"]
        )
        assert one(w, "branch")["action"] == "stay"
        assert one(w, "branch")["step"] == one(w, "saved")["step"] == 89
        assert (
            one(w, "complete")["step"] == total
            and one(w, "finish")["samples"] == 4 * total
        )
        assert not any(x["event"] == "loaded" for x in w)
        assert hashes(w, "saved") == hashes(workers[rank ^ 8], "saved")
        assert hashes(w, "finish") == hashes(workers[rank ^ 8], "finish")
        assert one(w, "branch")["mono"] < updates(w)[90]["begin"]
    pairs, late = audit.paired(path, workers, 1, total)
    before = {k: {i: v for i, v in ops.items() if i <= 89} for k, ops in pairs.items()}
    after = {k: {i: v for i, v in ops.items() if i > 89} for k, ops in pairs.items()}
    checks = audit.communication(path, before, after)
    return workers, checks, late


def _durations(original, finished, total):
    progress = updates(original[0])
    clock = dict(
        update40=progress[40]["mono"],
        update89=progress[89]["mono"],
        saved=one(original[0], "saved")["mono"],
        branch=one(original[0], "branch")["mono"],
        first=updates(finished[0])[90]["mono"],
        last=updates(finished[0])[total]["mono"],
        finish=one(finished[0], "complete")["mono"],
    )
    assert all(x < y for x, y in zip(clock.values(), list(clock.values())[1:]))
    return {k: (clock["finish"] - v) / 1e9 for k, v in clock.items()}


def _compare(stay, stopped, resumed, total):
    """Report differences between independent runs, preserving valid timings."""
    mismatches = {
        f"{stage}_{key}": []
        for stage in ("checkpoint", "final")
        for key in ("model", "adamw")
    }
    errors = []
    for i in range(16):
        assert _layout(stay[i]) == _layout(stopped[i]) == _layout(resumed[i])
        assert _layout(stay[i])["seq"] == 128 and _layout(stay[i])["microbatches"] == 2
        for stage, event, peer in [
            ("checkpoint", "saved", stopped[i]),
            ("final", "finish", resumed[i]),
        ]:
            for key in ("model", "adamw"):
                if one(stay[i], event)[key] != one(peer, event)[key]:
                    mismatches[f"{stage}_{key}"].append(i)
        left = updates(stay[i])
        before = updates(stopped[i])
        right = before | updates(resumed[i])
        for w in (stay[i], stopped[i]):
            boundary = one(w, "boundary")
            assert updates(w)[40]["mono"] < boundary["mono"] < updates(w)[41]["begin"]
            assert boundary["qp_errors"] == (2 if i in (8, 12) else 0)
            assert (
                updates(w)[89]["mono"]
                < one(w, "saved")["mono"]
                < one(w, "branch")["mono"]
            )
        assert len(right) == len(left) == total
        for step, x in left.items():
            if x["loss"] is not None:
                errors.append(abs(x["loss"] - right[step]["loss"]))
    return dict(
        checkpoint_matches=all(
            not mismatches[f"checkpoint_{k}"] for k in ("model", "adamw")
        ),
        final_matches=all(not mismatches[f"final_{k}"] for k in ("model", "adamw")),
        mismatched_ranks=mismatches,
        different_loss_records=sum(v != 0 for v in errors),
        max_abs_loss_difference=max(errors),
    )


def metrics(stay: Path, move: Path, total: int) -> dict:
    """Audit both paths and return paired elapsed times in seconds and tokens/s."""
    if not __debug__:
        raise RuntimeError("Enable Python assertions for evidence checks")
    if type(total) is not int or total <= 105:
        raise ValueError(
            "Provide the final absolute update, at least 106 for steady rates"
        )
    stay, move = Path(stay), Path(move)
    a = stay / "result/node-0/auto1"
    b = move / "result/node-0/auto1"
    c = move / "result/node-0/resume1"
    assert (move / "result/selected").read_text().strip() == "stop"
    assert load(a / "domain.json") == load(b / "domain.json")
    moved = audit.audit(move, total=total)
    assert devices(a) == moved["hosts"]
    hosts = [*moved["hosts"], moved["restored"][1]]
    stay_id = load(a / "manifest.json")["attempt"]
    assert stay_id != moved["attempt"]
    stayed_log, left_build = _outer(stay, stay_id, hosts)
    moved_log, right_build = _outer(move, moved["attempt"], hosts)
    assert left_build == right_build
    assert not any(e["event"] in ("fenced", "common") for e in stayed_log)
    stayed, stay_checks, stay_late = _stay(stay, total)
    stopped, resumed = proof(b, True), proof(c, False)
    _relay(a, stayed)
    _relay(b, stopped)
    _relay(c, resumed, True)
    for report in (stay_checks, moved["communication"]):
        assert report["rail"] == 0 and report["direct"] == [[0, 8], [4, 12]]
        assert report["paired_collectives"] == [8 * 89, 8 * (total - 89)]
    equality = _compare(stayed, stopped, resumed, total)
    s = _durations(stayed, stayed, total)
    m = _durations(stopped, resumed, total)
    common = one(moved_log, "common")
    assert common["request"] == moved["request"] and common["step"] == 90
    clock = moved["node0_clock_ns"]
    assert clock["first"] <= common["mono"] <= clock["confirmed"]
    tokens = 512 * (total - 89)
    return dict(
        total=total,
        remaining_after_fault=total - 40,
        remaining_after_decision=total - 89,
        attempts=dict(stay=stay_id, move=moved["attempt"]),
        experiment=dict(
            stay=_experiment(stay, stayed_log, hosts, total),
            move=_experiment(move, moved_log, hosts, total),
        ),
        hosts=hosts,
        layout=moved["layout"],
        request=moved["request"],
        **equality,
        stay_s=s["branch"],
        move_s=m["branch"],
        saved_s=s["branch"] - m["branch"],
        stay_from_update89_s=s["update89"],
        move_from_update89_s=m["update89"],
        saved_from_update89_s=s["update89"] - m["update89"],
        stay_from_update40_s=s["update40"],
        move_from_update40_s=m["update40"],
        saved_from_update40_s=s["update40"] - m["update40"],
        stay_gate_s=s["update89"] - s["branch"],
        move_gate_s=m["update89"] - m["branch"],
        handover_s=moved["branch_to_rank0_update_s"],
        branch_to_common_s=(common["mono"] - clock["branch"]) / 1e9,
        branch_to_confirmed_s=(clock["confirmed"] - clock["branch"]) / 1e9,
        stay_tps=tokens / s["branch"],
        move_tps=tokens / m["branch"],
        stay_steady_tps=rate(stayed, 105, total),
        move_steady_tps=moved["new_steady_tps"],
        pre_fault_tps=dict(stay=rate(stayed, 16, 40), move=moved["healthy_tps"]),
        before_branch_tps=dict(stay=rate(stayed, 57, 89), move=moved["rerouted_tps"]),
        paired_collectives_per_arm=8 * total,
        late_end_observations=dict(
            stay=stay_late, move=sum(moved["end_observed_after_step"])
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stay", type=Path)
    parser.add_argument("move", type=Path)
    parser.add_argument(
        "--total",
        type=int,
        required=True,
        help="Final absolute update, including the first 89",
    )
    opts = parser.parse_args()
    print(
        json.dumps(metrics(opts.stay, opts.move, opts.total), indent=2, allow_nan=False)
    )
