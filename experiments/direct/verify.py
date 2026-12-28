"""Audit Slurm submissions, independently reconstructed prices, and retained work."""

import argparse
import csv
import hashlib
import io
from bisect import bisect_right
from pathlib import Path
from statistics import mean
from math import ceil

from experiments.direct.config import ARMS, SCENES, inputs, lane
from experiments.direct.updates import inspect, recount
from experiments.q32.verify import get, rows, only, find, calibration, reference
from experiments.q3_joint.verify import records
from experiments.role.verify import verify_run

BASE = Path(__file__).resolve().parents[3] / "outputs/CCLD-Direct"
NS = 10**9


def launcher(a, init, arm):
    batch = get(a / "batch.json")
    assert batch["job"] == init["job"] and batch["arm"] == arm
    assert batch["comm"] == "slurmstepd" and batch["nodes"] == "v[0001-0002]"
    assert batch["absent"] == dict(cluster_manager=True, adapters=True, ccld_sop=True)
    for root in (a, a / "next"):
        if not root.exists():
            continue
        for r in (0, 1):
            child = get(root / f"identity-{r}.json")
            assert (
                child["parent"] == batch["pid"] and child["absent"] == batch["absent"]
            )
            assert child["pid"] == get(root / f"ready-{r}.json")
            if root == a:
                assert child["job"] == batch["job"]
    return batch


def gross_savings(a, log, profile):
    """Audit each new price and each decision not to send one, including offers.
    This replays only what the workers had already reported at that decision.
    """
    streams = [find(rows(a / f"worker-{r}.jsonl"), "update") for r in (0, 1)]

    def interval(i, w):
        return max(s[i - 1]["mono"] - s[i - w - 1]["mono"] for s in streams) / (
            1000 * w
        )

    before = interval(40, 24)
    (sample,) = profile["history"]
    fast = ceil(before / (sample["after_tps"] / sample["before_tps"]))
    pause = ceil(1000 * sample["pause_s"])
    grants = []
    for x in log:
        if x["event"] not in ("grant", "unprofitable"):
            continue
        i, cp = x["common"], x["saved"]
        assert all(s[i - 1]["mono"] <= x["mono"] for s in streams)
        assert 0 < cp <= i < 288
        stay = int(interval(i, 16))
        net = (288 - i) * stay - (288 - cp) * fast - 1000 * pause
        qualifies = stay > before and net > 0
        if x["event"] == "grant":
            assert qualifies == x["worth"]
            grants.append(round(net / 1e6, 6))
        else:
            assert not qualifies
    return grants


def audit(folder, ref, hist):
    cfg = get(folder / "provision.json")
    assert cfg == inputs(folder.name)
    arm = cfg["arm"]
    a = folder / "a"
    init = get(a / "allocation.json")
    assert init["hosts"] == ["v0001", "v0002"] and init["epoch"] == 0
    assert init["delay_ms"] == 112 and init["profile"] == hist["profile"]
    assert all(init[k] == cfg[k] for k in ("withhold", "later_ms", "updates"))
    batch = launcher(a, init, arm)
    events = rows(folder / "events.jsonl")
    start = get(folder / "window.json")["start_ns"]
    s0, s1 = find(events, "snapshot")
    assert s0["jobs"]["a"]["NodeList"] == batch["nodes"]
    assert (
        s0["jobs"]["a"]["JobState"] == "RUNNING"
        and s0["jobs"]["a"]["JobId"] == batch["job"]
    )
    last = only(events, "batch_exit")
    assert (last["job"], last["batch"], last["state"], last["exitcode"]) == (
        batch["job"],
        "1",
        "COMPLETED",
        "0:0",
    )
    assert all(j["JobState"] == "COMPLETED" for j in s1["jobs"].values())
    assert len(s1["nodes"]) == 4 and all(
        n[:2] == ["IDLE", "gpu:0"] and n[2] in (None, "SOP2/NORMAL/0", "SOP2/READY/0")
        for n in s1["nodes"].values()
    )
    for check in find(events, "check"):
        assert check["native"] == "IDLE" and check["gres"] == "gpu:0"
        (test,) = [
            t
            for t in find(events, "test")
            if t["node"] == check["node"] and t["generation"] == check["generation"]
        ]
        assert check["mono"] < test["mono"] and test["result"] == "PASS"
    log = rows(a / "launcher.jsonl")
    assert only(log, "complete")["identity"]["pid"] == batch["pid"]
    assert only(log, "complete")["mono"] < last["mono"]
    retained, b, redo = inspect(folder, ref)
    assert len(retained) == 288 and len(b) == 100
    reports = recount(folder)
    planned = find(log, "offer_price")
    cancels = find(log, "cancel")
    grants = find(log, "grant")
    grant_values = gross_savings(a, log, init["profile"])
    if arm == "plain":
        assert reports == 0 and len(log) == 1 and not (a / "next").exists()
    else:
        assert only(log, "repair")["source"] == init["hosts"][1]
        assert reports >= len(planned)
        if arm == "once":
            assert not find(log, "revise")
        if arm == "save":
            previous = {}
            for m in log:
                if m["event"] in ("offer_price", "revise"):
                    assert previous.get(m["ticket"]) != m["saved"]
                    previous[m["ticket"]] = m["saved"]
    ctrl = (folder / "controller.log").read_text()
    assert "unverified_return" not in ctrl
    pick = next(row for row in records(ctrl, "compare") if row["node"] == "v0003")
    bid = get(folder / "b/demand.json")["job"]
    assert pick["ordinary"] == bid and pick["winner"] in (init["job"], bid)
    first = "A" if pick["winner"] == init["job"] else "B"
    (loan,) = records(ctrl, "lend")
    ordinary = only(events, "ordinary_start")
    assert loan["job"] == bid and loan["node"] == ordinary["receipt"]["NodeList"]
    arrival = only(events, "arrival")["mono"]
    assert start < arrival < ordinary["mono"] < b[0]
    decisions = records(ctrl, "decision")
    ack = [r for r in decisions if r["status"] == "VERIFIED"]
    moved = (a / "next").exists()
    assert len(ack) == int(moved)
    loaded = 0
    lost_grant = 0
    if moved:
        plan = get(a / "retire.json")
        loaded = plan["checkpoint"]
        assert (
            ack[0]["request"] == plan["request"] and ack[0]["node"] == plan["hosts"][1]
        )
        (grant,) = [g for g in grants if g["ticket"] == plan["request"]]
        assert grant["saved"] == loaded
        lost_grant = int(not grant["worth"])
        assert not (arm == "revoke" and lost_grant)
        assert only(log, "delivery")["receipt"]["new_host"] == plan["hosts"][1]
        assert (
            only(log, "verified")["reply"]
            == "VERIFIED:" + plan["request"] + ":" + plan["hosts"][1]
        )
        assert only(log, "release")["kept"]["NumNodes"] == "2"
        assert "DIRECT_BATCH retained" in (folder / "batch-ctld.log").read_text()
        assert any(check["node"] == init["hosts"][1] for check in find(events, "check"))
    end = max(retained[-1], b[-1])

    def seconds(ns):
        return round((ns - start) / NS, 6)

    out = dict(
        case=folder.name,
        scene=cfg["scene"],
        arm=arm,
        block=cfg["block"],
        first=first,
        first_s=seconds(int(pick["ms"]) * 10**6),
        reports=reports,
        requests=len(planned),
        revisions=len(find(log, "revise")),
        cancels=len(cancels),
        grants=len(grants),
        negative_offers=sum(1 for g in grants if not g["worth"]),
        last_grant_estimate_s=grant_values[-1] if grant_values else None,
        withdraw_stage="|".join(c["reason"] for c in cancels),
        withdraw_at="|".join(str(c["common"]) for c in cancels),
        moved=int(moved),
        negative_at_grant=lost_grant,
        loaded=loaded,
        replayed=redo,
        arrival_s=seconds(arrival),
        wait_s=round((b[0] - arrival) / NS, 6),
        train_s=seconds(retained[-1]),
        ordinary_s=seconds(b[-1]),
        both_s=seconds(end),
        all_returned_s=seconds(s1["mono"]),
        drain_sps=round(388 * 6 * NS / (end - start), 6),
    )
    for sec in (24, 30, 36, 45):
        aa, bb = (bisect_right(ts, start + sec * NS) for ts in (retained, b))
        out[f"a{sec}"] = aa
        out[f"b{sec}"] = bb
        out[f"sps{sec}"] = round(6 * (aa + bb) / sec, 6)
    return out


METRICS = (
    "train_s",
    "wait_s",
    "ordinary_s",
    "both_s",
    "replayed",
    "reports",
    "sps24",
    "sps30",
    "sps36",
    "sps45",
    "all_returned_s",
    "drain_sps",
)


def contrast(trials):
    summary = []
    paired = []
    for scene in (*SCENES, "all"):
        group = {}
        for arm in ARMS:
            bykey = {
                (t["scene"], t["block"]): t
                for t in trials
                if scene in ("all", t["scene"]) and arm == t["arm"]
            }
            assert len(bykey) == (8 if scene == "all" else 2)
            group[arm] = bykey
            batch = list(bykey.values())
            totals = {
                k: sum(t[k] for t in batch)
                for k in ("requests", "cancels", "moved", "negative_at_grant")
            }
            summary.append(
                dict(
                    scene=scene,
                    arm=arm,
                    n=len(batch),
                    a_first=sum(t["first"] == "A" for t in batch),
                    **totals,
                    **{col: round(mean(t[col] for t in batch), 6) for col in METRICS},
                )
            )
        for base, arm in [*zip(ARMS, ARMS[1:]), ("plain", "revoke")]:
            pre, post = group[base], group[arm]
            assert pre.keys() == post.keys()
            paired.append(
                dict(
                    scene=scene,
                    base=base,
                    arm=arm,
                    n=len(pre),
                    changed=sum(pre[k]["first"] != post[k]["first"] for k in pre),
                    **{
                        "delta_"
                        + col: round(mean(post[k][col] - pre[k][col] for k in pre), 6)
                        for col in METRICS
                    },
                )
            )
    return summary, paired


def check(folder):
    manifest = verify_run(folder)
    for key in manifest:
        assert not key.startswith(
            ("adapters/", "ccld_sop/", "hcu-training-reliability/")
        )
    for name in (
        "launch.py",
        "price.py",
        "port.py",
        "neutral.py",
        "frontend.patch",
        "config.py",
    ):
        sub = "cluster/" if name in ("frontend.patch", "config.py") else "tests/"
        assert (
            manifest[sub + name]
            == hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        )
    result = folder / "result"
    names = [n for i in range(4) for n in lane(i)]
    build = (result / "build-run.log").read_text().splitlines()
    assert "NO_CM" in build and "BUILD_OK" in build
    for head in ("START ", "END "):
        assert sorted(x[len(head) :] for x in build if x.startswith(head)) == sorted(
            ["calibrate", *names]
        )
    ref = reference(0, steps=288)
    hist = calibration(result / "calibrate", ref)
    return [audit(result / n, ref, hist) for n in sorted(names)]


def main(write):
    trials = check(BASE / "live")
    summary, paired = contrast(trials)
    for name, table in (("trials", trials), ("summary", summary), ("paired", paired)):
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
        target = BASE / ("move-" + name + ".csv")
        if write:
            target.write_text(buf.getvalue())
        assert target.read_text() == buf.getvalue()
    print(
        "Verified",
        len(trials),
        "Slurm batch jobs and",
        len(trials) * 388,
        "retained updates.",
    )
    for x in summary:
        print(
            *(
                x[k]
                for k in (
                    "scene",
                    "arm",
                    "a_first",
                    "moved",
                    "cancels",
                    "negative_at_grant",
                    "train_s",
                    "wait_s",
                    "both_s",
                    "sps36",
                )
            )
        )


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--write", action="store_true")
    main(args.parse_args().write)
