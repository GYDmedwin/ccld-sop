"""Verify the real scheduling chain and aggregate retained CPU training work."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import tarfile

from experiments.cover.config import inputs, LANES, POLICIES
from experiments.cover.progress import measure, get, rows, slog
from tools.prepare_metastack import ROOT

ARCHIVE = ROOT.parent / "outputs/CCLD-Cover"


def select(ctrl, kind, **kw):
    return [
        x
        for x in slog(ctrl, "SOP_ASYNC " + kind + " ")
        if all(x.get(k) == str(v) for k, v in kw.items())
    ]


def sources(block):
    root = block / "run"
    assert (root / "outer.exit").read_text().strip() == "0"
    log = (root / "control.log").read_text()
    assert all(
        x in log
        for x in (
            "CHECKED_IDLE_TWICE",
            "PROBE_ACCOUNTED",
            "PARENT_STILL_RUNNING",
            "RESERVE_OK",
        )
    )
    acct = (root / "accounting.txt").read_text()
    assert acct.startswith("COMPLETED|") and "gres/dcu" not in acct and "cpu=48" in acct
    d = root / "result"
    groups = [set(x.split(",")) for x in (d / "affinity").read_text().splitlines()]
    assert (
        len(groups) == 4
        and all(len(x) == 12 for x in groups)
        and len(set.union(*groups)) == 48
    )
    with tarfile.open(block / "source.tgz") as kit:
        hashes = dict(
            (k, v)
            for v, k in (
                s.split("  ", 1)
                for s in kit.extractfile("kit.sha256").read().decode().splitlines()
            )
        )
        for path, digest in hashes.items():
            assert sha256(kit.extractfile(path).read()).hexdigest() == digest, path
        assert (d / "source-check.txt").read_text().splitlines() == [
            k + ": OK" for k in hashes
        ]
        joint = ROOT / "adapters/metastack/controller/joint.inc"
        assert (
            kit.extractfile("metastack/joint.inc").read()
            == b"#define SOP_COVER_CONTROL 1\n" + joint.read_bytes()
        )
        assert (
            kit.extractfile("adapters/standby.py").read()
            == (ROOT / "adapters/standby.py").read_bytes()
        )
        assert (
            kit.extractfile("cluster/config.py").read()
            == Path(__file__).with_name("config.py").read_bytes()
        )
    return hashes


def audit(root, scene, policy):
    cfg = get(root / "provision.json")
    assert cfg == inputs(scene, cfg["start_ms"])
    assert (root.parent / "limits").read_text().strip() == "2 0 adaptive"
    limit = POLICIES[policy]
    assert (root.parent / "cover").read_text().strip() == limit
    ctrl = (root / "controller.log").read_text()
    ev = rows(root / "events.jsonl")
    start = get(root / "window.json")["start_ns"]
    data = measure(root)
    a = data["per_job"]["a"]
    assert all(not (root / k / "hold.json").exists() for k in data["rigid"])
    assert all(x["hist"] == "live" for x in select(ctrl, "pressure"))
    assert len(select(ctrl, "demand")) == len(select(ctrl, "refill")) == 3
    assert {x["request"] for x in select(ctrl, "demand")} == {
        p["request"] for p in data["rigid"].values()
    }
    final = next(e for e in ev if e["event"] == "snapshot" and e["phase"] == "final")
    assert len(final["nodes"]) == 13
    assert all(
        state in ("IDLE", "DOWN") and used == "gpu:0"
        for state, used, note in final["nodes"].values()
    )
    assert sum(note == "SOP2/READY/0" for st, g, note in final["nodes"].values()) == 2
    # Verify PASS before every reuse. A live grant may precede the health RPC reply.
    for event in select(ctrl, "state"):
        if event["after"] in ("LEASED", "LENT"):
            assert event["before"] == "READY"
        if event["after"] == "READY":
            assert event["before"] == "CHECKING" and event["reason"] == "PASS"
    probes = select(ctrl, "cover", job=a["job"])
    # A hard request may win the race to the first PASS. Keep the run but
    # require direct proof of that ordering before accepting zero probes.
    first = probes[0] if probes else None
    assert select(ctrl, "stock", guard=2, rev=0)
    assert select(ctrl, "protect", previous=2, guard=1)
    demand = select(ctrl, "demand")
    assert [v["job"] for v in demand] == [data["rigid"][k]["job"] for k in "hcz"]
    if first:
        assert select(ctrl, "typical", request=first["request"])
        assert int(demand[0]["ms"]) < int(first["ms"]) < int(demand[1]["ms"])
        assert first["node"] == "v0009"
        assert first["next"] in ("none", data["rigid"]["h"]["node"])
    else:
        c = data["rigid"]["c"]
        assert not data["a_move"] and c["node"] == "v0009"
        initial = next(x for x in ev if x["event"] == "test" and x["node"] == c["node"])
        assert initial["result"] == "PASS" and int(demand[1]["ms"]) * 10**6 < initial["mono"]
        assert int(select(ctrl, "typical", job=a["job"])[0]["ms"]) < int(demand[1]["ms"])
        offer = select(ctrl, "decision", node=c["node"], status="OFFER")[0]
        assert offer["request"] == c["request"] and offer["reason"] == "minimum"
        assert not select(ctrl, "decision", job=a["job"], status="OFFER")
    assert sorted(x["request"] for x in select(ctrl, "refill")) == sorted(
        x["request"] for x in demand
    )
    assert all(
        r["node"] == "none" for r in select(ctrl, "standby", action="REGISTERED")
    )
    bids = [
        e for e in rows(root / "a/capacity.jsonl") if e["event"] in ("move", "refresh")
    ]
    for bid in bids:
        work = bid["work"]
        cid = bid["request"]["request_id"]
        assert bid["request"]["minimum"] == 0 and bid["request"]["target"] == 1
        assert select(
            ctrl,
            "typical",
            request=cid,
            fast_us=work["typical_fast_us"],
            stay_us=work["typical_stay_us"],
            pause=work["typical_pause_ms"],
        )
        assert select(
            ctrl,
            "price",
            request=cid,
            fast_us=work["fast_us"],
            stay_us=work["stay_us"],
            pause=work["pause_ms"],
            step=work["update"],
            left=work["remaining"],
            redo=work["replay"],
        )
    granted = [x for x in probes if x["allow"] == "1"]
    assert len(granted) <= 1
    for x in probes:
        assert x["ready"] == x["guard"] == "1" and x["limit"] == limit
        eta = int(x["eta"])
        if x["next"] != "none":
            assert x["next"] != x["node"] and eta > 0
            assert select(ctrl, "review", node=x["next"], due_ms=int(x["ms"]) + eta)
        else:
            assert eta == 0
        expected = policy == "U" or policy == "E" and 0 < eta <= int(limit)
        assert x["allow"] == str(int(expected))
    if granted:
        x = granted[0]
        assert select(
            ctrl, "decision", status="OFFER", request=x["request"], node=x["node"]
        )
        assert data["a_move"] and a["node"] == x["node"]
    # H was already running on the second public slot. Only its first physical
    # inspection after release is varied. Later reviews use the same delay.
    check = next(
        x
        for x in ev
        if x["event"] == "check" and x["node"] == data["rigid"]["h"]["node"]
    )
    test = next(
        x
        for x in ev
        if x["event"] == "test"
        and x["node"] == check["node"]
        and x["generation"] == check["generation"]
    )
    ack = next(
        x
        for x in ev
        if x["event"] == "pass_ack"
        and x["node"] == check["node"]
        and x["generation"] == check["generation"]
    )
    assert check["hint"] == cfg["hint_ms"] and check["delay"] == cfg["physical_ms"]
    assert check["mono"] < test["mono"] < ack["mono"]

    def when(x):
        return (x["mono"] - start) / 1e9

    x = granted[0] if granted else first
    data["cover"] = dict(
        probes=len(probes),
        used=bool(granted),
        at_s=(int(x["ms"]) * 1000000 - start) / 1e9 if x else None,
        node=x["node"] if x else None,
        next=x["next"] if x else None,
        eta_s=int(x["eta"]) / 1000 if x and x["next"] != "none" else None,
        check_s=when(check),
        pass_before_s=when(test),
        pass_after_s=when(ack),
        pressure=[int(v["depth"]) for v in select(ctrl, "demand")],
        guard=[int(v["guard"]) for v in select(ctrl, "stock")],
        offer_s=a.get("readback_s"),
        resume_s=a.get("resume_s"),
    )
    return data


def flatten(block, scene, policy, w):
    v = w["cover"]
    return dict(
        block=block,
        scene=scene,
        policy=policy,
        opportunity=int(bool(v["probes"])),
        protected_move=int(v["used"]),
        a_move=int(w["a_move"]),
        decision_s=v["at_s"],
        expected_s=v["eta_s"],
        review_submitted_s=v["pass_before_s"],
        review_confirmed_s=v["pass_after_s"],
        a_readback_s=v["offer_s"],
        a_resume_s=v["resume_s"],
        a_finish_s=w["a_finish_s"],
        **{k + "_wait_s": r["wait_s"] for k, r in w["rigid"].items()},
        c_request_s=w["rigid"]["c"]["request_s"],
        c_readback_s=w["rigid"]["c"]["readback_s"],
        c_resume_s=w["rigid"]["c"]["first_s"],
        c_host=w["rigid"]["c"]["node"],
        rigid_mean_s=w["rigid_wait_s"]["mean"],
        rigid_max_s=w["rigid_wait_s"]["max"],
        normal_mean_s=w["normal_wait_s"]["mean"],
        normal_max_s=w["normal_wait_s"]["max"],
        **{"sps_" + str(t): r for t, r in w["sps"].items()},
        finish_sps=w["finish_sps"],
        drain_sps=w["drain_sps"],
        samples=w["samples"],
        last_s=w["last_update_s"],
        drain_s=w["drained_s"]
    )


def table(items):
    import io

    stream = io.StringIO()
    w = csv.DictWriter(stream, list(items[0]), lineterminator="\n")
    w.writeheader()
    for x in items:
        w.writerow({k: round(v, 6) if type(v) is float else v for k, v in x.items()})
    return stream.getvalue()


def pairs(items):
    by_key = {(r["block"], r["scene"], r["policy"]): r for r in items}
    result = []
    for (block, scene, policy), focus in by_key.items():
        if policy != "E":
            continue
        for base in ("S", "U"):
            other = by_key[block, scene, base]
            result.append(
                dict(
                    block=block,
                    scene=scene,
                    comparison="E-" + base,
                    a_saved_s=other["a_finish_s"] - focus["a_finish_s"],
                    **{
                        k: focus[k] - other[k]
                        for k in (
                            "c_wait_s",
                            "z_wait_s",
                            "normal_mean_s",
                            "rigid_mean_s",
                        )
                    },
                    **{
                        k + "_pct": 100 * (focus[k] / other[k] - 1)
                        for k in (
                            "sps_30",
                            "sps_45",
                            "sps_60",
                            "sps_80",
                            "finish_sps",
                            "drain_sps",
                        )
                    }
                )
            )
    return result


def analyze(folder, write=False):
    blocks = sorted(folder.glob("round[0-9]"))
    assert blocks
    items = []
    jobs = []
    raw = {}
    first = None
    for block in blocks:
        files = sources(block)
        comparable = {k: v for k, v in files.items() if k != "cluster/isolated.sh"}
        if first is not None:
            assert comparable == first
        first = comparable
        for scene, _ in LANES:
            for policy in POLICIES:
                name = scene + "-" + policy
                w = audit(block / "run/result" / name / "w0", scene, policy)
                raw[block.name + "/" + name] = w
                record = flatten(block.name, scene, policy, w)
                items.append(record)
                for job, j in w["per_job"].items():
                    jobs.append(
                        dict(
                            block=block.name,
                            scene=scene,
                            policy=policy,
                            key=job,
                            job=j["job"],
                            steps=j["steps"],
                            first_s=j["start_s"],
                            finish_s=j["finish_s"],
                            wait_s=j.get("wait_s"),
                            new_step_s=j.get("first_s"),
                            **{"steps_" + str(t): n for t, n in j["retained"].items()}
                        )
                    )
                print(
                    block.name,
                    name,
                    *(
                        round(record[k], 3) if record[k] != None else "-"
                        for k in (
                            "protected_move",
                            "expected_s",
                            "review_confirmed_s",
                            "a_finish_s",
                            "c_wait_s",
                            "z_wait_s",
                            "normal_mean_s",
                            "sps_80",
                            "drain_sps",
                        )
                    ),
                    flush=True
                )
    summary = []
    for scene in [s for s, _ in LANES] + ["all"]:
        for policy in POLICIES:
            subset = [
                w
                for w in items
                if (scene == "all" or w["scene"] == scene) and w["policy"] == policy
            ]
            summary.append(
                dict(
                    scene=scene,
                    policy=policy,
                    n=len(subset),
                    moves=sum(r["a_move"] for r in subset),
                    opportunities=sum(r["opportunity"] for r in subset),
                    last_spare=sum(r["protected_move"] for r in subset),
                    **{
                        k: mean(w[k] for w in subset)
                        for k in (
                            "a_finish_s",
                            "c_wait_s",
                            "z_wait_s",
                            "rigid_mean_s",
                            "normal_mean_s",
                            "sps_30",
                            "sps_45",
                            "sps_60",
                            "sps_80",
                        )
                    },
                    max_wait_s=max(w["rigid_max_s"] for w in subset),
                    finish_sps=sum(w["samples"] for w in subset)
                    / sum(w["last_s"] for w in subset),
                    drain_sps=sum(w["samples"] for w in subset)
                    / sum(w["drain_s"] for w in subset)
                )
            )
    for name, data in [
        ("trials.csv", table(items)),
        ("pairs.csv", table(pairs(items))),
        ("jobs.csv", table(jobs)),
        ("summary.csv", table(summary)),
        ("evidence.json", json.dumps(raw, indent=2) + "\n"),
    ]:
        path = folder / name
        if write:
            path.write_text(data)
        else:
            assert data == path.read_text(), name


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    analyze(args.folder, args.write)
