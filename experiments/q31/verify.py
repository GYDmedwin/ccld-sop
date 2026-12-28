"""Offline checks of raw rank receipts, private Slurm transitions and CM decisions."""

import hashlib
from pathlib import Path
import struct
import json
import sys
import argparse
from functools import lru_cache
from tools.prepare_metastack import ROOT

sys.path[:0] = [str(ROOT / ".build"), str(ROOT.parent / "outputs/CCLD-Reserve/tests")]
from cluster_manager.runtime.recovery_policy import check_first_update
from verify import check_steps, compare_telemetry, get, rows, find, only, slog


def f32(val):
    return struct.unpack("<f", struct.pack("<f", val))[0]


@lru_cache
def reference(n):
    # Recompute the two local gradients and float32 rounding without Torch or TCP.
    w = [0.0] * 64
    expected = []
    for i in range(1, n + 1):
        bias = f32((i % 7) / 100)
        for j, x in enumerate(w):
            d0 = f32(f32(x - j / 64) - bias)
            d1 = f32(f32(x - j / 32) - bias)
            w[j] = f32(x - f32(f32(2 * d0 + 2 * d1) * f32(0.01)))
        expected.append(hashlib.sha256(struct.pack("<64f", *w)).hexdigest())
    return expected


def training(a):
    conf = get(a / "allocation.json")
    n = conf["updates"]
    status = get(a / "cm-status.json")
    assert status["step_evidence"]["common_update"] == n
    assert status["decision"] == get(a / "cm-plan.json")
    assert (
        status["decision"]["action"] == "CONTINUE"
        and status["decision"]["training"] == "degraded"
    )
    assert status["decision"]["transport"] == "frames_repaired"
    assert not (a / "plan.json").exists()
    commits = []
    digests = []
    for rank in [0, 1]:
        pid = get(a / f"ready-{rank}.json")
        worker = rows(a / f"worker-{rank}.jsonl")
        assert {v["worker_pid"] for v in worker} == {pid}
        op = rows(a / f"collective-{rank}.jsonl")
        assert [(v["seq"], v["lane"]) for v in op] == [
            (i, int(i >= 41)) for i in range(1, n + 1)
        ]
        (repair,) = rows(a / f"transport-{rank}.jsonl")
        assert (
            repair["event"] == ("peer_eof", "reconnected")[rank] and repair["seq"] == 41
        )
        digests.append(repair["digest"])
        steps = rows(a / "steps" / f'{conf["attempt"]}-{rank}.jsonl')
        assert [(v["iteration"], v["pid"], v["skipped"]) for v in steps] == [
            (k, pid, False) for k in range(1, n + 1)
        ]
        updates = find(worker, "update")
        assert [v["step"] for v in updates] == list(range(1, n + 1))
        assert [v["digest"] for v in updates] == reference(n)
        commits.append([v["mono"] for v in updates])
    assert len(set(digests)) == 1
    times = [(min(pair), max(pair)) for pair in zip(*commits)]
    assert times == sorted(times)
    return times


def case(folder):
    a, c = folder / "a", folder / "c"
    fast = folder.name == "fast-fixed0"
    healthy, failed = ("v0007", "v0006") if fast else ("v0006", "v0007")
    events = rows(folder / "events.jsonl")
    initial, during, final = find(events, "snapshot")
    for snap in [initial, during, final]:
        for key in ["a", "c"]:
            job, hosts = snap["jobs"][key]
            assert job["JobState"] == "RUNNING" and job["Restarts"] == "0"
            for attr in ["JobId", "StartTime"]:
                assert job[attr] == initial["jobs"][key][0][attr]
        assert snap["jobs"]["a"][1] == ["v0001", "v0002"]
        assert snap["nodes"][failed] == ["IDLE", "gpu:0", "SOP2/QUARANTINED/0"]
    for snap in [initial, during]:
        assert snap["nodes"][healthy] == [
            "IDLE",
            "gpu:0",
            "SOP2/" + ("READY" if fast else "CHECKING") + "/0",
        ]
    commits = training(a)
    log = (folder / "controller.log").read_text()
    alog = rows(a / "capacity.jsonl")
    asks, replies, costs = [find(alog, k) for k in ("ask", "quote", "estimate")]
    assert len(alog) == len(asks) + len(replies) + len(costs) + 1
    assert only(alog, "complete")["action"] == "CONTINUE"
    messages = slog(log, "SOP_ASYNC quote ")
    assert len(messages) == len(asks) == len(replies) > 1
    assert len({r["request"]["request_id"] for r in asks}) == len(asks)
    assert asks[0]["mono"] < during["mono"]
    assert (
        replies[0]["candidate"] == healthy and (replies[0]["ready_in_s"] == 0) == fast
    )
    assert replies[-1]["candidate"] is None
    assert len(costs) == sum(x["candidate"] is not None for x in replies) > 0
    overlap = inside = calls_with_updates = 0
    for ask, reply, msg in zip(asks, replies, messages):
        req = ask["request"]
        assert req == reply["request"] and req["minimum"] == 0 and req["target"] == 1
        assert msg["job"] == req["job_id"] == initial["jobs"]["a"][0]["JobId"]
        assert ask["rates"]["before"] > ask["rates"]["current"]
        node = reply["candidate"]
        assert node in (healthy, None)
        eta = round(reply["ready_in_s"] * 1000) if node else "unknown"
        assert msg["result"] == f'QUOTE:{req["request_id"]}:{node or "none"}:{eta}'
        start, end = reply["call_start"], reply["call_end"]
        assert ask["mono"] <= start <= end <= reply["mono"]
        count = sum(start < lo <= hi < end for lo, hi in commits)
        calls_with_updates += int(count > 0)
        overlap += count
        inside += sum(ask["mono"] < lo <= hi < reply["mono"] for lo, hi in commits)
        if node:
            (estimate,) = [x for x in costs if x["quote_id"] == req["request_id"]]
            assert estimate["ready_in_s"] == reply["ready_in_s"]
            assert estimate["common"] == reply["common"] >= req["update"]
            assert estimate["verdict"] in ("too_late", "no_comparable_replacements")
    assert inside > 0
    assert overlap > 0
    b = get(c / "state.json")
    pre = b["committed"]
    plan = get(c / "plan.json")
    status = get(c / "cm-status.json")
    exit = get(c / "process_exit.json")
    (alarm,) = [v for v in rows(c / "watch/watch.jsonl") if v["kind"] == "H1"]
    assert (
        alarm["global_roots"] == [1]
        and alarm["op_count"] == pre + 1
        and alarm["parallel_domain"] == "DP"
    )
    assert (
        status["first_observed_exit"]["pid"]
        == exit["pid"]
        == only(events, "inject")["pid"]
        == b["pids"]["1"]
    )
    assert b["batch"] == 6 and b["micro"] == 2 and pre == plan["replay"] - 1
    assert plan["mode"] == "replace" and plan["failed"] == 1
    assert plan["rank_to_host"] == {"0": "v0003", "1": healthy, "2": "v0005"}
    assert (plan["old_epoch"], plan["new_epoch"]) == (0, 1)
    decision = get(c / "cm-plan.json")
    assert decision == status["decision"] and decision["action"] == "REPLACE"
    assert decision["from_step"] == pre and decision["target"] == [
        "v0003",
        healthy,
        "v0005",
    ]
    ledger = rows(c / "capacity.jsonl")
    assert [x["event"] for x in ledger] == [
        "submit",
        "readback",
        "activate",
        "resumed",
        "verified",
    ]
    sent, received, activated, resumed, verified = ledger
    req = sent["request"]
    token = req["request_id"]
    job = req["job_id"]
    assert job == b["job"] and req["attempt"] == b["attempt"]
    assert (
        req["minimum"] == req["target"] == 1
        and req["update"] == pre
        and req["retained"] == ["v0003", "v0005"]
    )
    delivery = received["receipt"]
    assert (
        delivery["status"] == "DELIVERED"
        and delivery["request"] == token == plan["request"]
    )
    assert delivery["new_host"] == healthy and delivery["donor"] != job
    assert (
        delivery["allocation"]
        == sorted(plan["rank_to_host"].values())
        == final["jobs"]["c"][1]
    )
    assert (
        delivery["job_receipt"]["JobId"] == job
        and delivery["job_receipt"]["Restarts"] == "0"
    )
    assert delivery["gres"] == {h: "gpu:8" for h in delivery["allocation"]}
    assert delivery["node_states"] == {h: "ALLOCATED" for h in delivery["allocation"]}
    assert activated["plan"] == plan
    assert verified["reply"] == f"VERIFIED:{token}:{healthy}"
    assert final["nodes"][healthy] == ["ALLOCATED", "gpu:8", f"SOP2/VERIFIED/{job}"]
    assert final["nodes"]["v0004"][0] == "DOWN"
    assert (
        asks[0]["mono"]
        < sent["mono"]
        < received["mono"]
        < activated["mono"]
        < resumed["mono"]
        < verified["mono"]
    )
    assert sent["mono"] < replies[-1]["mono"]
    needs = slog(log, "SOP_ASYNC need ")
    assert len(needs) == 1 and needs[0]["job"] == job and needs[0]["request"] == token
    decisions = slog(log, "SOP_ASYNC decision ")
    assert [x["status"] for x in decisions] == [
        "QUEUED",
        "OFFER",
        "DELIVERED",
        "VERIFIED",
    ]
    assert all(x["job"] == job and x["request"] == token for x in decisions)
    assert all(x["node"] == healthy for x in decisions[1:])
    transitions = [x for x in slog(log, "SOP_ASYNC state ") if x["node"] == healthy]
    assert [x["after"] for x in transitions] == [
        "CHECKING",
        "READY",
        "LEASED",
        "TRANSFERRING",
        "IN_USE",
        "VERIFIED",
    ]
    assert transitions[1]["reason"] == "PASS" and all(
        x["owner"] == job for x in transitions[2:]
    )
    assert (log.index("reason=PASS") < log.index("status=QUEUED")) == fast
    assert log.index("reason=PASS") < log.index("status=OFFER")
    assert log.count("SOP_ASYNC merged ") == 1
    queued = log.split("status=QUEUED", 1)[1]
    assert all(
        m["result"].endswith(":none:unknown") for m in slog(queued, "SOP_ASYNC quote ")
    )
    (spare,) = [
        x for x in find(rows(c / "timeline.jsonl"), "spawn") if x["tag"] == "spare"
    ]
    assert spare["host"] == healthy and spare["rank"] == 1
    assert get(c / "allocation.json")["attempt"] == req["attempt"]
    assert get(a / "allocation.json")["attempt"] == asks[0]["request"]["attempt"]
    assert (
        check_first_update(b, plan, get(c / "first_commit.json"))
        == resumed["proof"]
        == verified["first"]
    )
    times = check_steps(c, plan["members"], b, plan)
    last = get(c / "committed.json")["step"]
    assert compare_telemetry(c, 0, [0, 1, 2], pre) == pre * 3
    assert compare_telemetry(c, 1, plan["members"], last - pre) == (last - pre) * 3
    # CLOCK_MONOTONIC is common to all processes in this single-host pilot.
    assert (
        times[pre - 4]
        < sent["mono"]
        < received["mono"]
        < times[pre - 3]
        <= resumed["mono"]
    )
    at_submit = [
        q
        for q in replies
        if q["candidate"] and q["call_start"] < sent["mono"] < q["call_end"]
    ]
    return dict(
        scene=folder.name,
        quotes=len(asks),
        priced=len(costs),
        first_eta_s=replies[0]["ready_in_s"],
        a_updates=len(commits),
        quote_calls_with_update=calls_with_updates,
        updates_inside_quote=overlap,
        concurrent_quotes=[
            dict(
                request_id=q["request"]["request_id"],
                eta_s=q["ready_in_s"],
                read_after_submit_ms=round((q["mono"] - sent["mono"]) / 1e6, 2),
            )
            for q in at_submit
        ],
        updates_until_cm_receipt=inside,
        a_updates_during_need=sum(
            sent["mono"] < lo <= hi < received["mono"] for lo, hi in commits
        ),
        node=healthy,
        offer_ms=int(decisions[1]["elapsed_ms"]),
        delivered_ms=int(decisions[2]["elapsed_ms"]),
        cm_readback_ms=round((received["mono"] - sent["mono"]) / 1e6, 1),
        cm_first_proof_ms=round((resumed["mono"] - sent["mono"]) / 1e6, 1),
        pre=pre,
        first=pre + 1,
        last=last,
        resumed_updates=last - pre,
        commit_gap_ms=round((times[pre - 3] - times[pre - 4]) / 1e6, 1),
    )


def restore_previous_protocol(kit):
    """Only for rebuilding pre-fix archives. Never invoked by a new run."""
    import shutil
    import subprocess
    from experiments.q31.package import base

    driver = kit / "tests/workloads.py"
    text = driver.read_text()
    here = Path(__file__).resolve().parent
    (suite,) = [
        name
        for name in ("q31", "q32", "q33", "q3_joint")
        if text.splitlines()[0]
        == (here.parent / name / "workloads.py").read_text().splitlines()[0]
    ]
    patch = (here / "to_protocol.patch").read_text()
    # E0 and ETA adjust the review delay in one context line.
    if 'if initial else cfg["return_ms"]' in text:
        patch = patch.replace("if initial else 750", 'if initial else cfg["return_ms"]')
    old = driver.with_name(f"{suite}-driver.py")
    driver.rename(old)
    subprocess.run(
        [
            "git",
            "apply",
            "--no-index",
            "--reverse",
            "--include=adapters/*",
            "--include=metastack/*",
            f"--include=tests/{old.name}",
        ],
        cwd=kit,
        input=patch,
        text=True,
        check=True,
    )
    old.rename(driver)
    shutil.copyfile(base / "cluster/inventory.py", kit / "cluster/inventory.py")


def check_sources(folder, *, customize=None, archive_only=False):
    """Compare executed kit to a fresh build, including the staged native inputs."""
    import subprocess
    import tarfile
    import tempfile
    from experiments.q31.package import package

    def hashes(kit):
        with tarfile.open(kit) as src:
            data = src.extractfile("kit.sha256").read().decode()
            expected = {
                path: h
                for h, path in (line.split("  ", 1) for line in data.splitlines())
            }
            actual = {
                m.name: hashlib.sha256(src.extractfile(m).read()).hexdigest()
                for m in src
                if m.isfile() and m.name != "kit.sha256"
            }
            assert actual == expected
            return expected

    original = hashes(folder.parent / "inputs.tgz")
    assert set((folder / "source-check.txt").read_text().splitlines()) == {
        f"{k}: OK" for k in original
    }
    for line in (folder / "versions.txt").read_text().splitlines():
        digest, path = line.split("  ", 1)
        if path.startswith("/ft/metastack/"):
            assert original[path.removeprefix("/ft/")] == digest
    if archive_only:
        print("Archived inputs verified", len(original))
        return
    if "adapters/metastack/bridge.patch" in original:
        # At the time of the run, the build applied a patch to the archived
        # extension. Git now tracks its exact result in the controller directory.
        del original["adapters/metastack/bridge.patch"]
        assert (
            original.pop("adapters/metastack/capacity.inc")
            == original["metastack/capacity.inc"]
        )
    with tempfile.TemporaryDirectory() as tmp:
        tar = Path(tmp) / "kit.tgz"

        def prepare(kit):
            if customize:
                customize(kit)
            if original["cluster/inventory.py"] == (
                "71273f2f8c76ae14b1805398608d16b82fc376a0e29210068528cd46d2f7f334"
            ):
                restore_previous_protocol(kit)
            # Only the archived ETA arms used this version of the forecast.
            # Q3 / E0 omit the file. Fresh builds never enter this verifier.
            if original.get("metastack/next_ready.inc") == (
                "f198c4c9031171d44380f3ca72e9ed921c39561ee87dbb2a3a4e055ac48aaede"
            ):
                patch = Path(__file__).with_name("to_order_eta.patch")
                subprocess.run(
                    ["git", "apply", "--no-index", "--reverse", str(patch)],
                    cwd=kit / "metastack",
                    check=True,
                )

        package(
            tar,
            historical="adapters/checkpoints.py" not in original,
            driver_dispatch=original["tests/cm_live.py"] == (
                "ebf2e728b2afb31b339c99b4f29c07f9f9307c3346f10e2fe11af9f4624e3b92"
            ),
            customize=prepare,
            next_ready="metastack/next_ready.inc" in original,
            priority="cluster/priority_cases.py" in original,
        )
        current = hashes(tar)
        assert original == current, sorted(
            k
            for k in original.keys() | current.keys()
            if original.get(k) != current.get(k)
        )
    print("Rebuilt inputs verified", len(current))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", nargs="?", type=Path, default=ROOT.parent / "outputs/CCLD-Q31/result"
    )
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check-sources", action="store_true")
    parser.add_argument("--check-archive", action="store_true")
    args = parser.parse_args()
    if args.check_sources or args.check_archive:
        check_sources(args.folder, archive_only=not args.check_sources)
    data = [case(args.folder / d) for d in ("fast-fixed0", "slow-fixed0")]
    report = json.dumps(data, indent=2) + "\n"
    target = ROOT / "results/q31.json"
    if args.write:
        target.write_text(report)
    assert target.read_text() == report
    print(report, end="")
