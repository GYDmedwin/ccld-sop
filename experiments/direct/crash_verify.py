"""Replay local worker and batch receipts, never submitting a command to Slurm."""

import argparse
import csv
import hashlib
import io
from pathlib import Path
from statistics import mean

from experiments.direct.crash_package import ARMS, SCENES, lane
from experiments.role.verify import verify_run
from experiments.q32.verify import get, rows, find, only, reference, verify_step

BASE = Path(__file__).resolve().parents[3] / "outputs/CCLD-Direct"
ABSENT = dict(cluster_manager=True, adapters=True, ccld_sop=True)


def group(folder, batch, ref, begin, end, loaded):
    """Check interrupted and successful groups, including discarded updates."""
    init = get(folder / "allocation.json")
    clocks, proofs, pids, injected, notices = [], [], [], [], []
    for r in range(2):
        identity = get(folder / f"identity-{r}.json")
        pid = identity["pid"]
        pids.append(pid)
        assert identity["parent"] == batch["pid"] and identity["absent"] == ABSENT
        assert identity["job"] == batch["job"] == init["job"]
        (start,) = rows(folder / f"events/{r}.jsonl")
        assert (
            start["kind"] == "process_start"
            and start["rank"] == r
            and start["pid"] == pid
        )
        assert all(start[k] == init[k] for k in ("job", "attempt", "epoch"))
        assert start["host"] == init["hosts"][r]
        tag = folder / f"worker-{r}.jsonl"
        stream = rows(tag) if tag.exists() else []
        assert all(x["rank"] == r and x["worker_pid"] == pid for x in stream)
        proof_path = folder / f"proof-{r}.json"
        done = folder / f"done-{r}.json"
        report = folder / "steps" / f"{init['attempt']}-{r}.jsonl"
        collective = folder / f"collective-{r}.jsonl"
        assert done.exists() == proof_path.exists() == (end == 28)
        if not loaded:
            assert not stream and not collective.exists() and not report.exists()
            assert not (folder / f"ready-{r}.json").exists()
            error = (folder / f"process-{r}.log").read_text()
            assert "FileNotFoundError" in error and "iter_0000016/model.pt" in error
            continue
        assert get(folder / f"ready-{r}.json") == pid
        assert only(stream, "layout")["host"] == init["hosts"][r]
        if begin:
            restored = only(stream, "restored")
            assert (
                restored["step"] == begin and restored["state"] == ref[begin]["state"]
            )
            assert restored["host"] == init["hosts"][r]
        else:
            assert not find(stream, "restored")
        injected.extend(find(stream, "injected_exit"))
        notices.extend(find(stream, "save_notice"))
        updates = find(stream, "update")
        assert [u["step"] for u in updates] == list(range(begin + 1, end + 1))
        ops = rows(collective) if collective.exists() else []
        receipts = rows(report) if report.exists() else []
        for u, op, s in zip(updates, ops, receipts, strict=True):
            i = u["step"]
            assert u["indices"] == list(range(r, 6, 2)) and u["samples"] == i * 6
            verify_step(u, ref[i])
            assert op["worker_pid"] == pid and op["rank"] == r and op["seq"] == i
            assert (
                op["comm"] == "tcp"
                and op["lane"] == 0
                and u["begin"] < op["start"] < u["mono"]
            )
            assert all(
                s[k] == start[k]
                for k in ("pid", "rank", "job", "attempt", "epoch", "instance")
            )
            assert (
                s["kind"] == "step_end"
                and not s["skipped"]
                and s["iteration"] == i
                and s["consumed_samples"] == 6 * i
            )
        clocks.append([u["mono"] for u in updates])
        if end == 28:
            proof = get(proof_path)
            assert all(
                proof[k] == init[k] for k in ("job", "attempt", "epoch", "request")
            )
            assert (proof["pid"], proof["rank"], proof["host"], proof["step"]) == (
                pid,
                r,
                start["host"],
                begin + 1,
            )
            assert all(proof[k] == updates[0][k] for k in ("state", "gradient"))
            last = get(done)
            assert (
                last["pid"] == pid
                and last["step"] == 28
                and last["state"] == ref[28]["state"]
            )
            assert (
                updates[0]["mono"] <= proof["mono"] <= last["mono"]
                and updates[-1]["mono"] <= last["mono"]
            )
            proofs.append(proof)
    assert len(set(pids)) == 2
    times = [max(ab) for ab in zip(*clocks, strict=True)]
    assert all(i < j for i, j in zip(times, times[1:]))
    return pids, times, proofs, injected, notices


def audit(path, ref):
    scene, arm, rep = path.name.split("-")
    assert get(path / "provision.json") == dict(scene=scene, arm=arm, block=int(rep))
    root = path / "a"
    batch = get(root / "batch.json")
    job = batch["job"]
    assert batch["absent"] == ABSENT and batch["comm"].startswith("slurmstepd")
    assert batch["arm"] == arm and batch["nodes"] == "v[0001-0002]"
    events = rows(path / "events.jsonl")
    assert only(events, "submitted")["job"] == job
    start, finish = find(events, "snapshot")
    assert start["phase"] == "initial" and finish["phase"] == "final"
    receipt = only(events, "batch_exit")
    assert receipt["job"] == job and receipt["batch"] == "1"
    assert finish["jobs"] == {"a": receipt["receipt"]}
    assert start["jobs"]["a"]["JobState"] == "RUNNING"
    for x in (start, finish):
        info = x["jobs"]["a"]
        assert (
            info["JobId"] == job
            and info["BatchFlag"] == "1"
            and info["Restarts"] == "0"
        )
        assert info["NodeList"] == batch["nodes"] and info["NumNodes"] == "2"
        assert set(x["nodes"]) == {f"v{i:04d}" for i in range(1, 5)}
    for h, node in start["nodes"].items():
        assert node[:2] == (
            ["ALLOCATED", "gpu:8"] if h in ("v0001", "v0002") else ["IDLE", "gpu:0"]
        )
    assert all(x[:2] == ["IDLE", "gpu:0"] for x in finish["nodes"].values())
    init = get(root / "allocation.json")
    assert (
        init["hosts"] == ["v0001", "v0002"]
        and init["updates"] == 28
        and init["epoch"] == 0
    )
    pids, pre, _, faults, saves = group(root, batch, ref, 0, 19, True)
    (fault,) = faults
    assert (fault["rank"], fault["code"], fault["step"]) == (1, 47, 19)
    assert get(root / "saved.json") == 16
    assert [(s["rank"], s["step"], s["location"]) for s in saves] == [
        (0, 8, "checkpoints"),
        (0, 16, "unpublished" if scene == "missing" else "checkpoints"),
    ]
    log = rows(root / "retry.jsonl")
    assert log[0]["event"] == "failed" and log[0]["epoch"] == 0
    assert log[0]["codes"] == [1, 47] and log[0]["pids"] == pids
    assert start["mono"] < pre[0] < pre[-1] < fault["mono"] < log[0]["mono"]
    assert all(a["mono"] < b["mono"] for a, b in zip(log, log[1:]))
    assert log[-1]["mono"] < receipt["mono"] <= finish["mono"]
    # Read the outcomes from the private scheduler and the worker receipts.
    # Only subsequently check the predictions of the four proposed policies.
    attempt = bool(find(log, "restart"))
    status, exitcode = receipt["state"], receipt["exitcode"]
    done = status == "COMPLETED"
    assert status == receipt["receipt"]["JobState"] and status in (
        "FAILED",
        "COMPLETED",
    )
    assert exitcode == receipt["receipt"]["ExitCode"]
    assert exitcode == ("0:0" if done else "22:0" if attempt else "20:0")
    assert attempt == (arm != "plain")
    assert (root / "next").is_dir() == attempt
    announced = find(log, "declared")
    assert len(announced) == int(attempt and (arm != "confirm" or done))
    cp = loaded = first = lag = None
    post = []
    if not attempt:
        assert len(log) == 1 and not done
    else:
        restart = only(log, "restart")
        spawn = only(log, "spawned")
        cp = restart["checkpoint"]
        assert restart["latest"] == 16 and cp == (
            8 if scene == "missing" and arm != "latest" else 16
        )
        plan = get(root / "next/allocation.json")
        assert plan["epoch"] == 1 and plan["checkpoint"] == cp == spawn["checkpoint"]
        assert all(plan[k] == init[k] for k in ("job", "attempt", "hosts", "updates"))
        assert all(
            plan[k] == restart[k]
            for k in ("job", "attempt", "hosts", "epoch", "request")
        )
        assert all(x["epoch"] == 1 for x in log[1:])
        missing = not (root / "next/ready-0.json").exists()
        assert missing == (scene == "missing" and arm == "latest")
        new, post, proofs, extra, markers = group(
            root / "next", batch, ref, cp, 28 if done else cp, not missing
        )
        assert not set(new).intersection(pids) and new == spawn["pids"] and not markers
        assert [x["event"] for x in log[1:]] == ["restart", "spawned"] + (
            ["declared"] if announced else []
        ) + (["complete"] if done else ["failed"])
        if not missing:
            loaded = cp
        if scene == "early":
            (second,) = extra
            assert (second["rank"], second["code"], second["step"]) == (1, 48, cp)
            assert spawn["mono"] < second["mono"] < log[-1]["mono"]
            for rank in range(2):
                restore = only(rows(root / "next" / f"worker-{rank}.jsonl"), "restored")
                assert spawn["mono"] < restore["mono"] < second["mono"]
            assert not done
        else:
            assert not extra and done == (not missing)
        if done:
            assert log[-1]["step"] == 28 and log[-1]["state"] == ref[28]["state"]
            assert (
                len(post) == 28 - cp
                and spawn["mono"] < post[0] <= post[-1] < log[-1]["mono"]
            )
            first = post[0]
        else:
            assert log[-1]["pids"] == new and log[-1]["codes"] == (
                [1, 1] if missing else [1, 48]
            )
            assert not post and not proofs
        if announced:
            (claim,) = announced
            assert claim["checkpoint"] == cp
            if arm == "confirm":
                assert claim["basis"] == "proof" and claim["proofs"] == proofs
                assert max(p["mono"] for p in proofs) <= claim["mono"]
            else:
                assert claim["basis"] == "spawn" and claim["proofs"] == []
            if first is not None:
                lag = round((claim["mono"] - first) / 1e9, 6)
                assert (lag >= 0) == (arm == "confirm")
    # The first common update may only replay lost work. Step 20 is the
    # first update past the old group's last common step (19).
    next_progress = post[len(pre) - loaded] if post else None
    return dict(
        case=path.name,
        scene=scene,
        arm=arm,
        block=int(rep),
        job=job,
        slurm=status,
        exit_code=exitcode,
        attempted=int(attempt),
        selected=cp,
        loaded=loaded,
        announced=int(bool(announced)),
        resumed=int(first is not None),
        completed=int(done),
        false_resume=int(bool(announced) and not first),
        premature=int(lag is not None and lag < 0),
        claim_minus_update_s=lag,
        old_common=len(pre),
        new_common=len(post),
        first_step=cp + 1 if first else None,
        replayed=19 - cp if done else None,
        exit_to_first_s=round((first - fault["mono"]) / 1e9, 6) if first else None,
        exit_to_finish_s=round((post[-1] - fault["mono"]) / 1e9, 6) if done else None,
        exit_to_new_progress_s=(
            round((next_progress - fault["mono"]) / 1e9, 6) if next_progress else None
        ),
    )


def summarize(trials):
    for scene in (*SCENES, "all"):
        for arm in ARMS:
            subset = [
                r for r in trials if r["arm"] == arm and scene in (r["scene"], "all")
            ]
            assert len(subset) == (6 if scene == "all" else 2)
            counts = {
                k: sum(r[k] for r in subset)
                for k in (
                    "attempted",
                    "announced",
                    "resumed",
                    "completed",
                    "false_resume",
                    "premature",
                )
            }
            times = {}
            for k in (
                "replayed",
                "exit_to_first_s",
                "exit_to_finish_s",
                "claim_minus_update_s",
                "exit_to_new_progress_s",
            ):
                vals = [r[k] for r in subset if r[k] is not None]
                times["mean_" + k] = round(mean(vals), 6) if vals else None
            yield dict(scene=scene, arm=arm, n=len(subset), **counts, **times)


def main(write):
    folder = BASE / "crash"
    manifest = verify_run(folder)
    for src, rel in (
        ("retry.py", "tests/retry.py"),
        ("crash_driver.py", "tests/workloads.py"),
        ("neutral.py", "tests/neutral.py"),
    ):
        assert (
            manifest[rel]
            == hashlib.sha256(Path(__file__).with_name(src).read_bytes()).hexdigest()
        )
    assert not any(
        p.startswith(("adapters/", "ccld_sop/", "hcu-training-reliability/"))
        for p in manifest
    )
    names = sorted(case for k in range(4) for case in lane(k))
    assert len(names) == len(set(names)) == 24
    path = folder / "result"
    logs = (path / "build-run.log").read_text().splitlines()
    assert "NO_CM" in logs
    for tag in ("START", "END"):
        assert sorted(x.split()[1] for x in logs if x.startswith(tag + " ")) == names
    ref = reference(0, steps=28)
    trials = []
    for case in names:
        try:
            trials.append(audit(path / case, ref))
        except Exception as exc:
            exc.add_note("Failed receipt check in " + case)
            raise
    summary = list(summarize(trials))
    for label, table in (("trials", trials), ("summary", summary)):
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
        output = BASE / ("crash-" + label + ".csv")
        if write:
            output.write_text(stream.getvalue())
        assert output.read_text() == stream.getvalue()
    print(
        "Checked",
        len(trials),
        "batch jobs and",
        sum(2 * (x["old_common"] + x["new_common"]) for x in trials),
        "rank updates",
    )
    print(stream.getvalue().strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    main(parser.parse_args().write)
