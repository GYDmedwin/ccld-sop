"""Inspect saved process, step, placement and tensor receipts without a GPU."""

from hashlib import sha256
import json
import math
from pathlib import Path
import sys


def load(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def digest(value):
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def check_phase(nodes, phase, attempt, *, until=None):
    commands = [load(d / phase / "command.json") for d in nodes]
    cmd = commands[0]
    assert all(c == cmd for c in commands) and cmd["attempt"] == attempt
    cfg = cmd["config"]
    rows = sorted(
        [load(p) for d in nodes for p in (d / phase).glob("rank-*.json")],
        key=lambda r: r["rank"],
    )
    exits = sorted(
        [x for d in nodes for x in load(d / phase / "exit.json")],
        key=lambda x: x["rank"],
    )
    n = len(cmd["hosts"])
    assert (
        len(rows) == n == len(exits)
        and len({(r["host"], r["gpu_pci"]) for r in rows}) == n
    )
    first = cmd["checkpoint"] + 1
    end = cfg["fault"] if phase == "old" else (until or cfg["end"])
    batch = cfg["batch"]
    seen = {}
    losses = {i: {} for i in range(first, end + 1)}
    hashes = {}
    for i, (r, exit_info) in enumerate(zip(rows, exits)):
        assert r["rank"] == exit_info["rank"] == i and r["epoch"] == cmd["epoch"]
        assert r["request"] == cmd["request"] and r["attempt"] == attempt
        assert r["pid"] == exit_info["pid"] and r["instance"] == exit_info["instance"]
        assert exit_info["code"] == 0 or phase == "old" and exit_info["code"] == -9
        assert r["host"] == cmd["hosts"][i] and r["device"] == cmd["devices"][i]
        assert r["gpu_pci"] and r["hip"] and r["mcore"]
        g = {a: rs for a, rs in cmd["groups"] if i in rs}
        assert g == r["groups"] and r["dp_rank"] == g["DP"].index(i)
        assert [
            (s["iteration"], s["consumed_samples"], s["skipped"]) for s in r["steps"]
        ] == [(j, j * batch, False) for j in range(first, end + 1)]
        for step in range(first, end + 1):
            sample_ids = r["samples"][str(step)]
            assert sample_ids == list(
                range((step - 1) * batch + r["dp_rank"], step * batch, len(g["DP"]))
            )
            if i == g["TP"][0] and i == g["PP"][-1]:
                values = r["losses"][str(step)]
                assert len(values) == len(sample_ids)
                for sid, val in zip(sample_ids, values):
                    if r.get("loss_units") != "per_sample":
                        # Initial pilot retained a view of the scaled backward loss.
                        val *= len(sample_ids)
                    assert sid not in seen and math.isfinite(val)
                    seen[sid] = step
                    losses[step][sid] = val
        for step, h in r["hashes"].items():
            key = tuple(g["DP"]), step
            assert hashes.setdefault(key, h) == h
    assert sorted(seen) == list(range((first - 1) * batch, end * batch))
    return cmd, rows, losses


def discrepancy(rows, step):
    metrics = {}
    for name in ("weight", "exp_avg", "exp_avg_sq", "step"):
        xs = [r["measures"][str(step)][name] for r in rows]
        assert all(x["count"] > 0 and math.isfinite(x["sse"]) for x in xs)
        metrics[name] = dict(
            max_abs=max(x["max_abs"] for x in xs),
            relative_l2=math.sqrt(
                math.fsum(x["sse"] for x in xs) / math.fsum(x["ref_sq"] for x in xs)
            ),
        )
    assert metrics["step"]["max_abs"] == 0
    return metrics


def verify(folder):
    assert (folder / "outer.exit").read_text().strip() == "0"
    assert "PARENT_STILL_RUNNING" in (folder / "control.log").read_text()
    assert (folder / "job.log").read_text().count("ALL_DONE") == 2
    nodes = [folder / "result" / f"node-{v}" for v in (0, 1)]
    root = nodes[0]
    assert (root / "inputs.sha256").read_bytes() == (
        nodes[1] / "inputs.sha256"
    ).read_bytes()
    assert (root / "build.sha256").read_bytes() == (
        nodes[1] / "build.sha256"
    ).read_bytes()
    job = root / "job"
    plan = load(job / "cm-plan.json")
    attempt = plan["attempt"]
    (acct,) = [
        x.split("|")
        for x in (folder / "accounting.txt").read_text().splitlines()
        if x.startswith(attempt + "|")
    ]
    assert acct[1] == "COMPLETED" and acct[4] == "0:0"
    assert "gres/dcu=16" in acct[3] and "node=2" in acct[3]
    ownership = lines(root / "ownership.jsonl")
    assert len(ownership) >= 2 and all(
        x["StepId"] == attempt and x["State"] == "RUNNING" for x in ownership
    )
    assert (
        plan["action"] == "SHRINK"
        and plan["scope"] == "elastic_checkpoint"
        and plan["missing_nodes"] == 0
    )
    ctrl, control, base = check_phase(nodes, "control", attempt)
    orig, old, prior = check_phase(nodes, "old", attempt)
    cmd, new, resumed = check_phase(nodes, "new", attempt)
    cfg = orig["config"]
    assert cfg == ctrl["config"] == cmd["config"] and len(old) == 16
    save, fault, end, batch = map(cfg.get, ("save", "fault", "end", "batch"))
    assert all(
        x["hashes"][str(s)] == y["hashes"][str(s)]
        for x, y in zip(control, old)
        for s in (save, fault)
    )
    assert prior == {i: base[i] for i in prior}
    (lost,) = [load(p) for d in nodes for p in (d / "old").glob("unavailable.json")]
    failed = old[lost["rank"]]
    assert lost["code"] == -9 and (lost["pid"], lost["pci"]) == (
        failed["pid"],
        failed["gpu_pci"],
    )
    codes = {x["rank"]: x["code"] for d in nodes for x in load(d / "old" / "exit.json")}
    assert [i for i, rc in codes.items() if rc] == [lost["rank"]]
    slots = [(x["host"], x["gpu_pci"]) for x in new]
    assert set(slots) <= {(x["host"], x["gpu_pci"]) for x in old} - {
        (lost["host"], lost["pci"])
    }
    assert cmd["hosts"] == plan["target"] and cmd["partition"] == plan["partition"]
    part = plan["partition"]
    assert cmd["devices"] == part["devices"] and cmd["groups"] == part["groups"]
    for node in nodes:
        stop = load(node / "old" / "stop.json")
        assert stop["hosts"] == orig["hosts"] and stop["devices"] == orig["devices"]
        assert stop["old_instances"] == [r["instance"] for r in old]
        assert stop["request"] == cmd["request"]
    assert part["consumed_samples"] == save * batch and part["global_batch"] == batch
    catalogues = lines(job / "catalogue.jsonl")
    assert len(catalogues) == 3 and all(c == catalogues[0] for c in catalogues)
    catalog = catalogues[0]
    inventory = {tuple(s): v for s, v in catalog["devices"]}
    assert [k for k, v in inventory.items() if v == 0] == [
        (lost["host"], lost["device"])
    ]
    eligible = {
        p["name"]: p["load_s"] + (end - save) * p["step_s"]
        for p in catalog["profiles"]
        if all(inventory[tuple(k)] >= v for k, v in zip(p["slots"], p["peak_bytes"]))
    }
    assert len(eligible) > 1 and min(eligible, key=eligible.get) == part["name"]
    (chosen,) = [p for p in catalog["profiles"] if p["name"] == part["name"]]
    assert chosen["slots"] == [list(x) for x in zip(cmd["hosts"], cmd["devices"])]
    assert chosen["groups"] == cmd["groups"]
    assert chosen["shard_digests"] == [r["loaded"] for r in new]
    tp0, pp = cfg["tp"], cfg["pp"]
    size = tp0 * pp
    shards = [r["saved"]["digest"] for r in old[:size]]
    assert all(
        x["saved"]["digest"] == shards[i % size] == x["hashes"][str(save)]
        for i, x in enumerate(old)
    )
    assert (
        catalog["checkpoint_id"]
        == part["checkpoint_id"]
        == digest([dict(attempt=attempt, epoch=0), save, batch, tp0, pp, shards])
    )
    for r in new:
        proof = next(
            load(p) for d in nodes for p in (d / "new").glob(f'proof-{r["rank"]}.json')
        )
        assert proof["steps"] == r["steps"][:1] and proof["pid"] == r["pid"]
        g = r["groups"]
        stage = g["PP"].index(r["rank"])
        tensor = g["TP"].index(r["rank"])
        width = tp0 // len(g["TP"])
        offset = tp0 * stage + width * tensor
        assert proof["loaded"] == r["loaded"] == digest(shards[offset : offset + width])
    (action,) = lines(job / "job-impact.jsonl")
    trace = lines(job / "capacity.jsonl")
    assert [x["event"] for x in trace] == ["activate", "resumed", "verified"] and trace[
        -1
    ]["reply"] == "LOCAL"
    assert action["operation"] == cmd["request"] == trace[1]["proof"]["request"]
    proof = load(root / "proof.json")
    assert proof == trace[1]["proof"] == trace[2]["first"]
    assert (
        proof["digests_checked"]
        and proof["loaded"] == save
        and proof["first"] == save + 1
    )
    assert proof["instances"] == [r["instance"] for r in new]
    assert (action["action"], action["result"], action["basis"], action["common"]) == (
        "shrink",
        "resumed",
        save,
        save + 1,
    )
    progress = load(root / "resumed" / "cm-status.json")["step_evidence"]
    assert (
        progress["first_update_after_load"],
        progress["common_update"],
        progress["consumed_samples"],
    ) == (save + 1, end, end * batch)
    show = None
    if (root / "reference").is_dir():
        echo, ref, replay = check_phase(nodes, "reference", attempt)
        assert echo["hosts"] == cmd["hosts"] and echo["devices"] == cmd["devices"]
        assert echo["groups"] == cmd["groups"]
        show = dict(
            loads_equal=sum(r["loaded"] == q["loaded"] for r, q in zip(new, ref)),
            hashes_equal=sum(
                r["hashes"][str(i)] == q["hashes"][str(i)]
                for r, q in zip(new, ref)
                for i in resumed
            ),
            hashes_total=len(new) * len(resumed),
            losses_equal=resumed == replay,
        )
        assert show["loads_equal"] == len(new)

    def avg(indexed):
        return math.fsum(indexed.values()) / len(indexed)

    loss = {
        s: dict(
            control=avg(base[s]),
            resumed=avg(v),
            abs_diff=abs(avg(base[s]) - avg(v)),
            max_sample_diff=max(abs(base[s][i] - v[i]) for i in v),
        )
        for s, v in resumed.items()
    }
    return dict(
        attempt=attempt,
        slurm_elapsed=acct[2],
        fault=lost,
        layout=part["name"],
        feasible=len(eligible),
        selected_estimates_s=eligible,
        restored=len(new),
        devices=list(zip(cmd["hosts"], cmd["devices"])),
        old_matches_control=True,
        first=save + 1,
        first_new=fault + 1,
        samples=end * batch,
        step=end,
        mcore=old[0]["mcore"],
        hip=old[0]["hip"],
        torch=old[0]["torch"],
        arch=old[0]["arch"],
        global_batch=batch,
        activation_to_ack_s=(trace[1]["mono"] - trace[0]["mono"]) / 1e9,
        final=discrepancy(new, end),
        recomputed=discrepancy(new, fault),
        losses=loss,
        loss_source=new[0].get("loss_units", "reconstructed_from_scaled_log"),
        independent_reference=show,
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    print(json.dumps(verify(Path(sys.argv[1])), indent=2, allow_nan=False))
