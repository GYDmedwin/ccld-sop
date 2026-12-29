"""Verify in-flight authorization and replay against both hosts' original traces.

Compare only paired trials within a completed two-node step. Sender and receiver
monotonic clocks are independent. The connection, sequence, tag and request
identify a replay across hosts.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median

from ccld_sop.reroute import request_id
from experiments.hybrid_grant.audit import identities, paired
from experiments.job_gate.score import TRIAL, digest, outer
from experiments.one_side.verify import devices, hashes, lines, load, one, proof, rate, updates


SRC, DST = 8, 0
FAULT, END, CHUNKS = 41, 96, 32
RX = ("inject", "rx_cq_error", "flush_seen", "repost", "delivered")
TX = ("partial_write", "replay", "acked")
COMMAND = ("job_request", "job_approved", "job_permit")


def transport(path, workers, managed):
    """Read the original half-write, intentionally omitted from the live relay."""
    peer = path.parents[1] / "node-1" / path.name
    events = defaultdict(list)
    ends = defaultdict(list)
    for rank, worker in workers.items():
        source = peer if rank >= 8 else path
        layout = one(worker, "layout")
        name = f"transport-{rank}.jsonl"
        local = lines(source / name)
        if source == peer:
            assert [x for x in local if x["event"] not in ("inject", "partial_write")] == lines(
                path / name
            )
            for kind in ("worker", "collective"):
                file = f"{kind}-{rank}.jsonl"
                assert lines(peer / file) == lines(path / file)
            for kind in ("steps", "events"):
                file = Path(kind) / (layout["instance"] + ".jsonl")
                assert lines(peer / file) == lines(path / file)
        setup = {x["id"]: x["tx"] for x in local if x["event"] == "both_rts"}
        assert len(setup) == 2 and set(setup.values()) == {0, 1}
        for x in local:
            assert x["rank"] == rank and x["peer"] == rank ^ 8 and x["pid"] == layout["pid"]
            assert x["tx"] == setup[x["id"]] and x["primary"] == rank % 4
            assert x["paths"] == 4 and len(set(x["lids"])) == 4
            assert sum(x["hca_bytes"]) == x["primary_bytes"] + x["backup_bytes"]
            assert x["hca_bytes"][rank % 4] == x["primary_bytes"]
            kind = x["event"]
            if kind == "close":
                assert x["posted"] == x["completed"] == x["seq"] == CHUNKS * END
                assert sum(x["hca_bytes"]) == 4 * layout["buckets"][0] * END
                ends[x["id"]].append(x)
            elif kind not in ("both_rts", "progress"):
                events[kind].append(x)

    # A single receive-side error must not reroute the reverse direction or
    # any other DP pair. A second successful frame is logged on both endpoints.
    assert set(events) == set(RX + TX + (COMMAND if managed else ()))
    frame = {}
    for kind, rows in events.items():
        if kind in ("acked", "delivered"):
            first, second = rows
            assert second["seq"] == first["seq"] + 1 and second["mono"] >= first["mono"]
        else:
            (first,) = rows
        frame[kind] = first
    cut = frame["inject"]
    cid, seq = cut["id"], cut["seq"]
    assert (FAULT - 1) * CHUNKS < seq <= FAULT * CHUNKS
    for kind, rows in events.items():
        src = kind in TX or kind == "job_permit"
        for index, row in enumerate(rows):
            assert row["rank"] == (SRC if src else DST) and row["tx"] == int(src)
            assert row["id"] == cid and row["seq"] == seq + index
            if index == 0:
                assert row["tag"] == cut["tag"]
    assert len(ends) == 16 and cid in ends
    for key, records in ends.items():
        rx, tx = sorted(records, key=lambda x: x["tx"])
        assert rx["tx"] == 0 and tx["tx"] == 1 and rx["peer"] == tx["rank"]
        assert rx["hca_bytes"] == tx["hca_bytes"]
        for end in records:
            assert end["lane"] == int(key == cid)
            if key == cid:
                assert end["primary_bytes"] == cut["primary_bytes"]
                assert min(end["hca_bytes"][1:]) > 0
            else:
                assert end["backup_bytes"] == 0
    return frame, ends[cid][0]["hca_bytes"]


def authorization(path, mode, frame, starts):
    """Only the receiver and Job share a host clock."""
    file = path / "reroute.jsonl"
    if mode == "legacy":
        assert not file.exists()
        return None
    (row,) = lines(file)
    request, approved, permit = (frame[k] for k in COMMAND)
    report = row["report"]
    manifest = load(path / "manifest.json")
    assert row["request"] == approved["request"] == permit["request"] == request_id(report)
    assert all(
        frame[k]["request"] == row["request"] for k in ("repost", "replay", "acked", "delivered")
    )
    assert row["action"] == "REPLAY" and row["reason"] == "replay_available"
    assert all(report[k] == manifest[k] for k in ("job", "attempt", "epoch"))
    assert report["kind"] == "inflight" and report["ready"] is True
    assert report["src"] == SRC and report["dst"] == DST
    assert report["instance"] == starts[DST]["instance"] and report["pid"] == starts[DST]["pid"]
    assert report["cid"] == request["id"] and report["status"] == 5
    assert all(report[k] == request[k] for k in ("seq", "completed", "posted", "tag"))
    assert 0 < row["progress"] < FAULT
    assert row["planner_pid"] > 0 and row["planner_pid"] not in {
        starts[r]["pid"] for r in range(8)
    }
    assert request["mono"] <= row["received_ns"] <= row["decided_ns"] <= approved["mono"]
    assert 0 < row["decision_ns"] <= row["decided_ns"] - row["received_ns"]
    return row


def receipts(path, frame, command):
    """Check the interrupted frame, full replay, new delivery and later common progress."""
    cq = frame["rx_cq_error"]
    assert cq["status"] == frame["flush_seen"]["status"] == 5
    assert cq["completed"] + 1 == cq["seq"] <= cq["posted"]
    assert cq["lane"] == 0 and cq["backup_bytes"] == 0
    assert 0 < cq["bytes"] == 2 * frame["partial_write"]["bytes"]
    for kind in ("replay", "acked", "delivered"):
        x = frame[kind]
        assert x["bytes"] == cq["bytes"] and x["lane"] == 1 and x["hca"] == 1
        if kind != "replay":
            assert x["completed"] == x["seq"] and x["backup_bytes"] == x["bytes"]

    for r, order in (
        (DST, RX[:3] + (COMMAND[:2] if command else ()) + RX[3:]),
        (SRC, TX[:1] + (COMMAND[2:] if command else ()) + TX[1:]),
    ):
        ops = sorted(lines(path / f"collective-{r}.jsonl"), key=lambda x: x["seq"])
        op = ops[FAULT - 1]
        stamps = [op["start"], *(frame[k]["mono"] for k in order), op["end"]]
        assert stamps == sorted(stamps), (r, order, stamps)

    manifest = load(path / "manifest.json")
    impacts = lines(path / "job-impact.jsonl")
    (operation,) = {i["operation"] for i in impacts}
    assert re.fullmatch("[0-9a-f]{16}", operation)
    if command:
        assert operation == command["request"][:16]
    assert all(
        x["action"] == "reroute"
        and x["basis"] == FAULT
        and x["rail"] == 0
        and all(x[k] == manifest[k] for k in ("job", "attempt", "epoch"))
        for x in impacts
    )
    resumed = [x["common"] for x in impacts if x["result"] == "resumed"]
    assert resumed and all(FAULT < s <= END for s in resumed)
    history = [
        x for x in lines(path / "cm-history.jsonl") if x.get("transport") == "frames_repaired"
    ]
    assert history
    for x in history:
        if command:
            assert x["reroute_request"] == command["request"]
        (repair,) = x["repairs"]
        assert repair["connection"] == cq["id"] and repair["sequence"] == cq["seq"]
        assert (repair["src"], repair["dst"], repair["step"]) == (SRC, DST, FAULT)
        assert repair["size"] == cq["bytes"] and x["affected_dp"] == [[DST, SRC]]
    return resumed[0]


def timing(workers, frame, command, dp):
    def elapsed(a, b):
        assert frame[a]["rank"] == frame[b]["rank"]
        return (frame[b]["mono"] - frame[a]["mono"]) / 1e6

    normal = rate(workers, 16, FAULT - 1)
    post = rate(workers, FAULT, END)
    fault = 512e3 / rate(workers, FAULT - 1, FAULT)
    affected = dp[f"{DST}-{SRC}"]
    return dict(
        decision_us=command["decision_ns"] / 1e3 if command else 0.0,
        job_roundtrip_ms=elapsed("job_request", "job_approved") if command else 0.0,
        approval_to_repost_ms=elapsed("job_approved", "repost") if command else 0.0,
        permit_to_replay_ms=elapsed("job_permit", "replay") if command else 0.0,
        inject_to_cq_ms=elapsed("inject", "rx_cq_error"),
        cq_to_repost_ms=elapsed("rx_cq_error", "repost"),
        repost_to_delivery_ms=elapsed("repost", "delivered"),
        cq_to_delivery_ms=elapsed("rx_cq_error", "delivered"),
        inject_to_delivery_ms=elapsed("inject", "delivered"),
        partial_to_ack_ms=elapsed("partial_write", "acked"),
        normal_dp_ms=median(affected[s] for s in range(17, FAULT)),
        fault_dp_ms=affected[FAULT],
        post_dp_ms=median(affected[s] for s in range(FAULT + 1, END + 1)),
        fault_step_ms=fault,
        normal_step_ms=512e3 / normal,
        fault_excess_ms=fault - 512e3 / normal,
        normal_tps=normal,
        post_tps=post,
        post_loss_pct=100 * (1 - post / normal),
        training_s=max(
            one(w, "complete")["mono"] - updates(w)[1]["begin"] for w in workers.values()
        )
        / 1e9,
        warmed_s=(END - 16) * 512 / rate(workers, 16, END),
    )


def trial(path, mode=None):
    if mode is None:
        mode, _ = TRIAL.fullmatch(path.name).groups()
    assert mode in ("legacy", "job")
    hosts = devices(path)
    starts, _ = identities(path)
    workers = proof(path, True)
    dp, _ = paired(path, workers, 1, END)
    final, losses = [], []
    for r, w in workers.items():
        layout = one(w, "layout")
        assert layout["seq"] == 128 and layout["microbatches"] == 2
        assert not any(x["event"] in ("boundary", "saved", "loaded", "branch") for x in w)
        assert one(w, "finish")["samples"] == END * 4 and one(w, "complete")["step"] == END
        assert hashes(w, "finish") == hashes(workers[r ^ 8], "finish")
        final.append(hashes(w, "finish"))
        losses.append([x["loss"] for x in updates(w).values()])
    frame, byte_counts = transport(path, workers, mode == "job")
    row = authorization(path, mode, frame, starts)
    resumed = receipts(path, frame, row)
    cut = frame["rx_cq_error"]
    return dict(
        batch=path.parents[2].name,
        trial=path.name,
        mode=mode,
        attempt=starts[DST]["attempt"],
        hosts=hosts,
        steps=END,
        action=row["action"] if row else "LEGACY",
        reason=row["reason"] if row else None,
        request=row["request"] if row else "",
        delivered_connections=1,
        resumed_step=resumed,
        connection=cut["id"],
        sequence=cut["seq"],
        outstanding_receives=cut["posted"] - cut["completed"],
        partial_bytes=frame["partial_write"]["bytes"],
        replay_bytes=cut["bytes"],
        hca_bytes=byte_counts,
        metrics=timing(workers, frame, row, dp),
        prefix_loss_sha256=digest([x[: FAULT - 1] for x in losses]),
        loss_sha256=digest(losses),
        model_optimizer_sha256=digest(final),
    )


def paired_changes(runs, pattern=TRIAL, modes=("legacy", "job")):
    groups = defaultdict(dict)
    for row in runs:
        key = row["batch"], pattern.fullmatch(row["trial"])[2]
        groups[key][row["mode"]] = row
    changes = []
    for (batch, pair), group in groups.items():
        if len(group) != 2:
            continue
        old, new = (group[m] for m in modes)
        assert old["hosts"] == new["hosts"]
        assert old["attempt"].rsplit(".", 1)[0] == new["attempt"].rsplit(".", 1)[0]
        assert old["sequence"] == new["sequence"] and old["replay_bytes"] == new["replay_bytes"]
        a, b = old["metrics"], new["metrics"]
        delta = dict(batch=batch, pair=pair, order=list(group))
        for name in a:
            if name.endswith(("_ms", "_us")):
                delta[name] = b[name] - a[name]
            elif name.endswith(("_s", "_tps")):
                delta[name + "_pct"] = 100 * (b[name] / a[name] - 1)
        changes.append(delta)
    if not changes:
        return {}
    stats = {
        k: median(d[k] for d in changes) for k in changes[0] if k.endswith(("_ms", "_us", "_pct"))
    }
    return dict(deltas=changes, median=stats)


def score(folders, *, pattern=TRIAL, check=trial, modes=("legacy", "job")):
    if not __debug__:
        raise RuntimeError("verification requires Python assertions")
    runs, batches, builds = [], [], set()
    for folder in folders:
        roots = [folder / "result" / f"node-{i}" for i in range(2)]
        names = [
            {p.name for p in root.iterdir() if p.is_dir() and pattern.fullmatch(p.name)}
            for root in roots
        ]
        assert names[0] and names[0] == names[1], folder
        (build,) = {
            tuple(
                (root / f).read_text() for f in ("build.sha256", "plugin.sha256", "inputs.sha256")
            )
            for root in roots
        }
        builds.add(build)
        group = []
        for name in sorted(names[0]):
            try:
                group.append(check(roots[0] / name))
            except Exception as exc:
                exc.add_note(f"Checking {folder}/{name}")
                raise
        batches.append(outer(folder, group))
        runs.extend(sorted(group, key=lambda row: int(row["attempt"].split(".")[-1])))
    if len(builds) != 1:
        raise ValueError("different builds, run with --separate to inspect each batch")
    assert len({r["attempt"] for r in runs}) == len(runs), "duplicate execution"
    for key in ("prefix_loss_sha256", "loss_sha256", "model_optimizer_sha256"):
        assert len({r[key] for r in runs}) == 1, key
    medians = {}
    for mode in modes:
        rows = [r["metrics"] for r in runs if r["mode"] == mode]
        if rows:
            medians[mode] = {k: median(x[k] for x in rows) for k in rows[0]}
    return dict(
        batches=batches,
        trials=runs,
        matched=paired_changes(runs, pattern, modes),
        medians=medians,
        same_build=True,
        same_hosts=len({r["hosts"] for r in runs}) == 1,
        windows=dict(
            normal="17-40",
            fault="41 (in-flight)",
            post="42-96",
            warmed="17-96",
            clock="receiver 0, sender 8, maximum of rank-local spans for training",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--separate", action="store_true", help="score each batch independently")
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    out = [score([p]) for p in args.folders] if args.separate else score(args.folders)
    print(json.dumps(out, indent=2, allow_nan=False))
