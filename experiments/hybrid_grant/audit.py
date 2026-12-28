"""Audit the hybrid-grant run using the two real workers' node logs per generation.

The transport observer and scheduler need not be installed on the audit host.
Recompute paired DP timings from CCL-D records, independently of the CM labels.
Only timestamps on the continuous first physical host are compared across epochs.
"""

import argparse
import json
from math import isclose, isfinite
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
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


def identities(path):
    """Check exact supervisor pairs and match all unaggregated rank receipts."""
    starts = {}
    exits = {}
    for file in (path / "events").glob("*.jsonl"):
        start, end = lines(file)
        assert file.stem == start["instance"] == end["instance"]
        assert start["kind"] == "process_start" and end["kind"] == "process_exit"
        assert end["code"] == 0 and end["planned"] is True
        assert all(
            start[k] == end[k]
            for k in ("pid", "host", "device", "rank", "attempt", "epoch")
        )
        assert start["observed_ns"] < end["observed_ns"]
        i = start["rank"]
        assert i not in starts
        starts[i], exits[i] = start, end
    assert set(starts) == set(range(16))
    assert {x["instance"] for x in starts.values()} == {
        f.stem for f in (path / "steps").glob("*.jsonl")
    }
    return starts, exits


def paired(path, workers, start, end):
    """Pair matching gradient buckets on the two local clocks, once per update."""
    records = {}
    late = 0
    for i, w in workers.items():
        ops = sorted(lines(path / f"collective-{i}.jsonl"), key=lambda row: row["seq"])
        assert len(ops) == end - start + 1
        layout = one(w, "layout")
        commit = updates(w)
        assert list(commit) == list(range(start, end + 1))
        for step, x in enumerate(ops, start):
            row = commit[step]
            assert x["local_rank"] == i // 8
            assert x["start"] < x["end"] and row["begin"] <= x["start"] <= row["mono"]
            # A collector can mark an end slightly after the host's device sync.
            late += int(x["end"] > row["mono"])
            assert layout["buckets"] == [x["count"]]
            assert isclose(x["ms"], (x["end"] - x["start"]) / 1e6)
            assert row["samples"] == step * 4 and row["worker_pid"] == layout["pid"]
            assert (row["loss"] is None) == (i % 8 < 4)
            if row["loss"] is not None:
                assert isfinite(row["loss"]) and 0 < row["loss"] < 100
        records[i] = ops
    comms = set()
    groups = {}
    for i in range(8):
        k = f"{i}-{i+8}"
        groups[k] = {}
        (comm,) = {x["comm"] for x in records[i]}
        assert comm not in comms
        comms.add(comm)
        for step, (left, right) in enumerate(
            zip(records[i], records[i + 8], strict=True), start
        ):
            assert left["comm"] == right["comm"] == comm
            assert left["seq"] == right["seq"] and left["count"] == right["count"]
            groups[k][step] = max(left["ms"], right["ms"])
    return groups, late


def communication(old, before, after):
    health = load(old / "observed.json")
    history = lines(old / "cm-history.jsonl")
    repaired = [e for e in history if e["transport"] == "frames_repaired"]
    measured = [e for e in repaired if e["performance"] == "observed"]
    assert measured[-1]["common"] == 89 and all(e["worker_live"] for e in repaired)
    # The common step can advance before every CCL-D pair for that step is
    # available. The sealed health below must include the last complete window.
    assert measured[-1]["affected_dp"] == health["affected_dp"]
    assert health["transport"] == "frames_repaired"
    assert health["performance"] == "observed" and health["common"] == 89
    assert health["dp_groups"] == 8 and len(health["repairs"]) == 4
    assert all(
        x["step"] == 41 and x["method"] == "drained_boundary" for x in health["repairs"]
    )
    (rail,) = {x["primary"] for x in health["repairs"]}
    assert {x["fault_rank"] for x in health["repairs"]} == {8 + rail, 12 + rail}
    assert health["affected_dp"] == [[rail, rail + 8], [rail + 4, rail + 12]]
    changes = injection(old, rail)
    base = health["reference"]
    windows = health["windows"]
    assert [(w["first"], w["last"]) for w in [base, *windows]] == [
        (17, 40),
        (42, 57),
        (58, 73),
        (74, 89),
    ]
    for w in [base, *windows]:
        for k, ops in before.items():
            m = median(ops[i] for i in range(w["first"], w["last"] + 1))
            assert isclose(m, w["dp_ms"][k])
            if w is not base:
                assert isclose(w["dp_loss"][k], 1 - base["dp_ms"][k] / m, abs_tol=1e-10)
    assert before.keys() == after.keys()
    return dict(
        rail=rail,
        direct=health["affected_dp"],
        training=health["training"],
        first_repaired_common=repaired[0]["common"],
        first_measured_common=measured[0]["common"],
        gate_common=measured[-1]["common"],
        degraded=[k for k, v in health["communication"].items() if v == "degraded"],
        paired_collectives=[sum(map(len, x.values())) for x in (before, after)],
        median_ms={
            k: [
                v,
                *(w["dp_ms"][k] for w in windows[-2:]),
                median(t for i, t in after[k].items() if i >= 106),
            ]
            for k, v in base["dp_ms"].items()
        },
        redirected_bytes=changes,
    )


def audit(directory, *, total=889):
    d = Path(directory)
    first = d / "result/node-0"
    old, new = first / "auto1", first / "resume1"
    hosts, moved = devices(old), devices(new)
    assert hosts[0] == moved[0] and moved[1] not in hosts
    for filename in ("build.sha256", "plugin.sha256"):
        assert (
            len({(d / f"result/node-{i}" / filename).read_text() for i in range(3)})
            == 1
        )
    ((lib, _),) = [
        row.split()
        for row in (first / "build.sha256").read_text().splitlines()
        if "librccl.so" in row
    ]
    a, b = load(old / "manifest.json"), load(new / "manifest.json")
    assert a["attempt"] == b["attempt"] and a["job"] == b["job"] == "mixed"
    assert a["checkpoint"] == b["checkpoint"] and b["resume_step"] == 89
    assert load(old / "domain.json") == load(new / "domain.json")
    previous, exited = identities(old)
    active, done = identities(new)
    assert not (
        {x["instance"] for x in previous.values()}
        & {x["instance"] for x in active.values()}
    )
    old_join = max(exited[i]["observed_ns"] for i in range(8))
    new_birth = min(active[i]["observed_ns"] for i in range(8))
    assert old_join < new_birth
    old_data = proof(old, True)
    new_data = proof(new, False)
    before, late_old = paired(old, old_data, 1, 89)
    after, late_new = paired(new, new_data, 90, total)
    health = communication(old, before, after)
    snapshot = load(new / "restart-evidence.json")
    req = snapshot["request"]
    assert re.fullmatch("[0-9a-f]{16}", req) and snapshot["attempt"] == a["attempt"]
    assert (
        snapshot["epoch"] == 1
        and snapshot["checkpoint"] == 89
        and snapshot["first"] == 90
    )
    assert len(snapshot["ranks"]) == 16
    for i in range(16):
        left, right = old_data[i], new_data[i]
        assert one(left, "layout")["lib"] == one(right, "layout")["lib"] == lib
        row = snapshot["ranks"][i]
        assert row["rank"] == i and all(
            row[k] == active[i][k] for k in ("pid", "host", "instance")
        )
        assert row["device"] == i % 8
        assert one(left, "branch")["action"] == "stop"
        assert one(left, "saved")["step"] == one(right, "loaded")["step"] == 89
        assert (
            one(right, "confirmed")["request"] == one(right, "loaded")["request"] == req
        )
        assert (
            one(right, "confirmed")["step"] == 90
            and one(right, "complete")["step"] == total
        )
        assert (
            hashes(left, "saved")
            == hashes(left, "finish")
            == hashes(right, "loaded")
            == (row["model"], row["adamw"])
        )
        assert hashes(left, "saved") == hashes(old_data[i ^ 8], "saved")
        assert hashes(right, "finish") == hashes(new_data[i ^ 8], "finish")
        assert (
            updates(right)[90]["mono"]
            < one(right, "confirmed")["mono"]
            < updates(right)[91]["begin"]
        )
        assert not any(
            x["event"] in ("boundary_switch", "qp_readback", "rx_cq_error", "failed")
            for x in lines(new / f"transport-{i}.jsonl")
        )
        for traces, lifecycle, ended in (
            (left, previous, exited),
            (right, active, done),
        ):
            assert (
                lifecycle[i]["observed_ns"]
                < traces[0]["ns"]
                < traces[-1]["ns"]
                < ended[i]["observed_ns"]
            )
    t0 = one(old_data[0], "branch")["mono"]
    load_at = one(new_data[0], "loaded")["mono"]
    first_at = updates(new_data[0])[90]["mono"]
    proceed = one(new_data[0], "confirmed")["mono"]
    finish = one(new_data[0], "complete")["mono"]
    assert t0 < load_at < first_at < proceed < finish
    return dict(
        attempt=a["attempt"],
        request=req,
        loaded_rccl_sha256=lib,
        hosts=hosts,
        restored=moved,
        ranks_per_generation=16,
        layout={"DP": 2, "TP": 4, "PP": 2},
        saved=89,
        loaded=89,
        first=90,
        final=total,
        retained_samples=total * 4,
        matching_saved_and_loaded=16,
        matching_final_replica_pairs=8,
        communication=health,
        end_observed_after_step=[late_old, late_new],
        healthy_tps=rate(old_data, 16, 40),
        rerouted_tps=rate(old_data, 57, 89),
        new_steady_tps=rate(new_data, 105, total),
        branch_to_rank0_update_s=(first_at - t0) / 1e9,
        first_update_to_gate_s=(proceed - first_at) / 1e9,
        branch_to_completion_s=(finish - t0) / 1e9,
        remaining_tps_with_handover=512e9 * (total - 89) / (finish - t0),
        node0_clock_ns=dict(
            branch=t0,
            loaded=load_at,
            first=first_at,
            confirmed=proceed,
            finish=finish,
        ),
        node0_wall_ns=dict(joined=old_join, birth=new_birth),
    )


def check_idle(reading):
    """Physical readiness evidence, independent of the virtual GRES count."""
    assert reading["kfd"] == 0 and len(reading["vram_mib"]) == 8
    assert all(0 <= m < 32 for m in reading["vram_mib"])
    assert set(reading["ports"]) == set("0123")
    assert all(
        p["state"] == "4: ACTIVE" and int(p["lid"], 0) > 0
        for p in reading["ports"].values()
    )


def verify_dispatch(records, job, req, node, work):
    """Recompute the scheduler's comparison using only the submitted work."""

    def matching(kind, **fields):
        for line in records:
            marker = "SOP_ASYNC " + kind + " "
            if marker in line:
                values = dict(re.findall(r"(\w+)=([^\s]+)", line.split(marker, 1)[1]))
                if all(values.get(k) == v for k, v in fields.items()):
                    yield values

    (price,) = matching("price", job=job, request=req)
    assert all(
        int(price[k]) == work[key]
        for k, key in [
            ("step", "update"),
            ("left", "remaining"),
            ("redo", "replay"),
            ("fast_us", "fast_us"),
            ("stay_us", "stay_us"),
            ("pause", "pause_ms"),
        ]
    )
    (compare,) = matching("compare", node=node, move=job, winner=job)
    assert compare["ordinary"] == "0"
    window = int(compare["window"])
    ms = int(compare["ms"]) - int(price["basis_ms"])
    assert ms >= 0
    elapsed = ms * 1000 // work["stay_us"]
    left = max(0, work["remaining"] - elapsed)
    stay = min(left, window * 1000 // work["stay_us"])
    move = max(0, window - work["pause_ms"]) * 1000 // work["fast_us"]
    useful = min(left, max(0, move - work["replay"] - elapsed))
    gain = max(0, useful - stay)
    assert int(compare["gain"]) == gain
    result = dict(window_ms=window, short_gain_updates=gain, price_age_ms=ms)
    if gain == 0:
        (solo,) = matching(
            "uncontested", job=job, request=req, node=node, ms=compare["ms"]
        )
        assert int(solo["age_us"]) == ms * 1000
        stay_us = max(0, work["remaining"] * work["stay_us"] - ms * 1000)
        move_us = (
            work["pause_ms"] * 1000
            + (work["remaining"] + work["replay"]) * work["fast_us"]
        )
        assert int(solo["stay_us"]) == stay_us > move_us == int(solo["move_us"])
        result.update(
            stay_s=stay_us / 1e6,
            move_s=move_us / 1e6,
            projected_saved_s=(stay_us - move_us) / 1e6,
        )
    return result


def verify_control(directory, report):
    """Link the workers to the two independent ledgers on physical node zero."""
    d = Path(directory) / "result/node-0"
    old, new = d / "auto1", d / "resume1"
    controller = d / "slurm"
    init = load(controller / "initial.json")
    final = load(controller / "final.json")
    rpc = lines(controller / "rpc.jsonl")
    chain = lines(d / "chain.jsonl")
    capacity = lines(old / "capacity.jsonl")
    assert all("error" not in x and x["run"] == init["run"] for x in rpc)
    assert len(set(x["ticket"] for x in rpc)) == len(rpc)
    for log, a, b in [
        (rpc, "start", "end"),
        (chain, "mono", "mono"),
        (capacity, "mono", "mono"),
    ]:
        assert all(x[a] <= x[b] for x in log)
        assert all(x[b] <= y[a] for x, y in zip(log, log[1:]))

    def call(op, receiver=None):
        (x,) = [
            row
            for row in rpc
            if row["op"] == op and (receiver is None or row["args"][0] == receiver)
        ]
        return x

    keep, source = report["hosts"]
    spare = report["restored"][1]
    physical = [keep, source, spare]
    virtual = ["v0001", "v0002", "v0003"]
    retained = virtual[:2]
    target = virtual[::2]
    job = init["job"]
    req = report["request"]
    attempt = report["attempt"]
    clock = report["node0_clock_ns"]
    assert init["hosts"] == retained and init["spare"] == virtual[2]
    assert one(chain, "initial")["map"] == dict(zip(physical, virtual))
    assert call("bind")["result"] == [job, attempt, 0]
    assert call("close")["result"] == final
    assert not (old / "hold.json").exists()

    # The CM must have seen the actual repaired connections and the independent
    # CCL-D observations before asking. A quote alone cannot authorize a stop.
    cm = load(old / "sealed.json")
    obs = load(old / "observed.json")
    incoming = one(chain, "ccld")
    assert incoming["report"]["communication"] == obs["communication"]
    assert incoming["report"]["connections"] == [
        x["connection"] for x in obs["repairs"]
    ]
    assert all(
        cm["health"][k] == obs[k]
        for k in ("repairs", "communication", "training", "common")
    )
    assert one(chain, "assess")["source"] == cm["source"] == source
    assert cm["outer"]["State"] == "RUNNING" and cm["outer"]["StepId"] == attempt
    choice = one(chain, "cm_choice")
    plan = choice["plan"]
    assert (
        plan == cm["plan"] and plan["action"] == "REPLACE" and plan["from_step"] == 89
    )
    assert plan["request"] == req and plan["attempt"] == attempt and plan["epoch"] == 0
    assert (
        plan["original"] == [keep] * 8 + [source] * 8
        and plan["target"] == [keep] * 8 + [spare] * 8
    )
    assert cm["benefit"]["verdict"] == "replace"
    assert isclose(
        report["healthy_tps"], cm["benefit"]["rates"]["before"], abs_tol=0.01
    )
    assert isclose(
        report["rerouted_tps"], cm["benefit"]["rates"]["current"], abs_tol=0.01
    )
    quote = call("quote")
    move = call("move")
    request, host, work, budget = move["args"]
    assert request == dict(
        job_id=job,
        attempt=attempt,
        epoch=0,
        minimum=0,
        target=1,
        request_id=req,
        update=89,
        retained=retained,
    )
    quoted = quote["result"]["request"]
    assert quote["args"] == [quoted] and quoted["request_id"] != req
    assert dict(quoted, request_id=req) == request
    assert host == virtual[1] and budget > 0
    policy_budget = report["final"] - 89
    if any(x["event"] == "experiment" for x in chain):
        experiment = one(chain, "experiment")
        assert experiment["remaining"] == policy_budget
        if experiment["arm"] == "truncate":
            assert policy_budget < 800
            policy_budget = 800
        else:
            assert experiment["arm"] in ("auto", "managed")
            if experiment["arm"] == "managed":
                assert plan["mode"] == "managed"
        assert experiment["policy_budget"] == policy_budget
    assert work["update"] == 89 and work["remaining"] == policy_budget
    assert work["replay"] == 0 and work["stay_us"] > work["fast_us"] > 0
    assert one(capacity, "move")["work"] == work
    (offer,) = [x for x in rpc if x["op"] == "status" and x["result"] == "OFFER"]
    assert offer["args"] == [request]
    delivery = call("readback")
    receipt = delivery["result"]
    assert receipt["status"] == "DELIVERED" and receipt["request"] == req
    assert receipt["new_host"] == virtual[2] and receipt["allocation"] == virtual
    assert receipt["donor"] and receipt["donor"] != job
    assert receipt["gres"] == dict.fromkeys(virtual, "gpu:8")
    assert receipt["node_states"] == dict.fromkeys(virtual, "ALLOCATED")
    assert cm["grant"] == dict(receipt, new_host=spare, allocation=physical)
    assert call("reconcile")["args"] == [request, virtual]
    checked = one(chain, "checked_grant")
    assert checked["node"] == spare and checked["allocation"] == physical
    check_idle(checked["reading"])
    assert (
        incoming["mono"]
        < quote["start"]
        < move["start"]
        < offer["start"]
        < delivery["end"]
        < checked["mono"]
        < choice["mono"]
        < clock["branch"]
    )
    # Managed publication enters the executor synchronously. Its retirement
    # callback records cm_choice only after the allocation was reconciled.
    reconcile = call("reconcile")
    if plan.get("mode") == "managed":
        assert (
            checked["mono"]
            < one(capacity, "approved")["mono"]
            < reconcile["start"]
            <= reconcile["end"]
            < one(capacity, "activate")["mono"]
            < choice["mono"]
        )
    else:
        assert choice["mono"] < reconcile["end"] < clock["branch"]

    # Wait for the *whole* old group to exit and for the *whole* new group
    # to perform a first optimizer update before acknowledging the grant.
    first, second = [x for x in chain if x["event"] == "start"]
    assert first["authorized"] == retained and first["placement"] == physical[:2]
    assert second["authorized"] == virtual and second["placement"] == physical[::2]
    assert first["epoch"] == 0 and second["epoch"] == 1 and second["request"] == req
    retired = one(chain, "fenced")
    assert sorted(retired["instances"]) == sorted(
        f.stem for f in (old / "events").glob("*.jsonl")
    )
    assert retired["request"] == req
    assert clock["branch"] < retired["mono"] < second["mono"] < clock["loaded"]
    common = one(chain, "common")
    proof = one(capacity, "resumed")["proof"]
    assert proof["request"] == common["request"] == req and proof["epoch"] == 1
    assert proof["digests_checked"] and common["hashes"] == 16
    assert (
        proof["first"] == common["step"] == 90
        and proof["loaded"] == common["loaded"] == 89
    )
    assert proof["hosts"] == plan["target"]
    assert proof["instances"] == [
        x["instance"] for x in load(new / "restart-evidence.json")["ranks"]
    ]
    ack = call("acknowledge")
    (payload,) = ack["args"]
    assert (
        payload["request"] == req
        and payload["mode"] == "replace"
        and payload["failed"] == 8
    )
    assert payload["rank_to_host"] == {str(i): target[i // 8] for i in range(16)}
    assert (
        ack["result"]
        == one(chain, "acknowledged")["reply"]
        == "VERIFIED:" + req + ":" + virtual[2]
    )
    release = call("release")
    assert release["args"] == [request, virtual[1], target]
    returned = one(chain, "released")
    assert returned["source"] == source and returned["kept"] == physical[::2]
    assert (
        clock["first"]
        < common["mono"]
        < ack["start"]
        < ack["end"]
        < release["start"]
        < release["end"]
        < returned["mono"]
        < clock["confirmed"]
    )

    ready = {}
    for h, n in ((spare, virtual[2]), (source, virtual[1])):
        check = call("check", n)
        result = call("result", n)
        (inspected,) = [
            x for x in chain if x["event"] == "inspection" and x["node"] == h
        ]
        (done,) = [x for x in chain if x["event"] == "ready" and x["node"] == h]
        assert check["result"] == inspected["round"] == done["round"] > 0
        assert result["args"] == [n, check["result"], True]
        assert result["result"] == done["reply"] == "SOP2/READY/0"
        check_idle(done["reading"])
        assert check["end"] < inspected["mono"] < result["start"] < done["mono"]
        if h == source:
            assert returned["mono"] < check["start"]
        else:
            assert done["mono"] < first["mono"]
        ready[h] = done
    assert final["job"][1] == one(chain, "completed")["allocation"] == target
    assert final["nodes"][virtual[1]]["Comment"] == "SOP2/READY/0"
    for n, record in final["nodes"].items():
        assert record["State"] == ("ALLOCATED" if n in target else "IDLE")
        assert record["GresUsed"].split("(")[0] == ("gpu:8" if n in target else "gpu:0")
    for state in (
        init["state"],
        receipt["job_receipt"],
        release["result"],
        final["job"][0],
    ):
        assert (
            state["JobId"] == job
            and state["JobState"] == "RUNNING"
            and state["Restarts"] == "0"
        )
        assert state["StartTime"] == init["state"]["StartTime"]
    return dict(
        outer_step=attempt,
        private_job=job,
        donor=receipt["donor"],
        initial=retained,
        expanded=virtual,
        final=target,
        quote_id=quoted["request_id"],
        estimate=work,
        dispatch=verify_dispatch(
            (controller / "controller.log").read_text().splitlines(),
            job,
            req,
            virtual[2],
            work,
        ),
        acknowledged=ack["result"],
        observation_to_delivery_s=(delivery["end"] - incoming["mono"]) / 1e9,
        branch_to_common_s=(common["mono"] - clock["branch"]) / 1e9,
        branch_to_ack_s=(ack["end"] - clock["branch"]) / 1e9,
        release_to_ready_s=(ready[source]["mono"] - release["end"]) / 1e9,
        rechecked=source,
        reinspection_round=ready[source]["round"],
        ready=ready[source]["reply"],
        physical_probe=ready[source]["reading"],
    )


def checked_parent(text, job):
    rows = [r.split() for r in text.splitlines() if r.startswith("PARENT ")]
    assert len(rows) == 2 and rows[0] == rows[1]
    _, jid, name, nodes = rows[0]
    assert jid == job and name in ("test", "rg_train") and nodes
    assert "PARENT_STILL_RUNNING" in text.splitlines()
    return name


def verify_outer(d, report, *, unused_spare=None):
    attempt = report["attempt"]
    job, step = attempt.split(".")
    assert (d / "outer.exit").read_text().strip() == "0"
    assert (d / "step.id").read_text().strip() == step
    account = (d / "accounting.txt").read_text().strip().split("|")
    assert account[:2] == [attempt, "COMPLETED"] and account[4] == "0:0"
    assert {"gres/dcu=24", "node=3"} <= set(account[3].split(","))
    text = (d / "control.log").read_text()
    parent_name = checked_parent(text, job)
    assert text.count("No KFD PIDs currently running!") == 6
    assert (d / "job.log").read_text().count("ALL_DONE") == 3
    root = d / "result"
    ledger = lines(root / "node-0/chain.jsonl")
    spare = report["restored"][1] if unused_spare is None else unused_spare
    hosts = list(report["hosts"]) + [spare]
    expected_epochs = ([0, 1], [0], [1]) if unused_spare is None else ([0], [0], [])
    for k, h in enumerate(hosts):
        epochs = []
        for i in range(14):
            src, dst = root / f"in-{k}-{i}", root / f"out-{k}-{i}"
            if src.stat().st_size == 0:
                assert dst.stat().st_size == 0
                continue
            a, b = load(src), load(dst)
            assert a["index"] == b["index"] == i and a["op"] == b["op"]
            assert (
                a["attempt"] == b["attempt"] == attempt and a["host"] == b["host"] == h
            )
            if a["op"] == "probe":
                assert a["ticket"] == b["ticket"]
                (evt,) = [
                    e
                    for e in ledger
                    if (
                        e["event"] == "ready"
                        and e["node"] == h
                        and e["round"] == a["ticket"]
                    )
                    or (
                        e["event"] == "checked_grant"
                        and e["node"] == h
                        and a["ticket"] == "grant"
                    )
                ]
                assert b["reading"] == evt["reading"]
            elif a["op"] == "train":
                epoch = a["epoch"]
                epochs.append(epoch)
                assert tuple(a["placement"]) == report["restored" if epoch else "hosts"]
                assert a["request"] == (report["request"] if epoch else None)
                assert h in a["placement"] and b["epoch"] == epoch
                check_idle(b["preflight"])
                check_idle(b["idle"])
                stage = "resume1" if epoch else "auto1"
                instances = {
                    p.stem
                    for p in (root / f"node-{k}" / stage / "events").glob("*.jsonl")
                    if lines(p)[0]["host"] == h
                }
                assert len(instances) == 8 and instances == set(b["instances"])
            else:
                assert a["op"] == "end"
        assert epochs == expected_epochs[k]
    return dict(elapsed=account[2], exit_code=account[4], parent=job, parent_name=parent_name)


def verify_review(d, report, required):
    root = d / "result/node-0"
    resume = root / "resume1"
    latest = load(resume / "cm-plan.json")
    status = load(resume / "cm-status.json")
    assert status["loaded"] == report["loaded"]
    assert status["first_after_load"] == report["first"]
    record = resume / "post-handoff.json"
    if not record.exists():
        if required:
            raise ValueError("missing CM follow-up")
        return dict(
            measured=False, action=latest["action"], transport=latest["transport"]
        )
    initial = load(resume / "first-plan.json")
    assert initial["action"] == "CONTINUE" and initial["reason"] == "progress_confirmed"
    assert initial["attempt"] == report["attempt"] and initial["epoch"] == 1
    observed = load(record)
    chain = one(lines(root / "chain.jsonl"), "post_handoff")
    h = observed["health"]
    assert chain["request"] == observed["request"] == report["request"]
    assert chain["step"] == h["common"] < report["final"]
    assert status["transport_health"] == h
    assert status["step_evidence"]["common_update"] == chain["step"]
    assert (
        report["node0_clock_ns"]["confirmed"]
        < chain["mono"]
        < report["node0_clock_ns"]["finish"]
    )
    assert (
        latest == observed["plan"]
        and latest["epoch"] == 1
        and latest["attempt"] == report["attempt"]
    )
    assert (
        latest["action"] == chain["plan"] == "CONTINUE"
        and latest["transport"] == h["transport"] == "no_repair_observed"
    )
    assert (
        h["performance"] == "observed"
        and h["training"] == chain["training"]
        and observed["coverage"]["valid"]
    )
    assert len(h["windows"]) >= 2 and not h["repairs"]
    ref = load(root / "auto1/observed.json")["reference"]["step_ms"]
    assert observed["previous_reference_ms"] == ref
    workers = proof(resume, False)
    pairs, _ = paired(resume, workers, 90, report["final"])
    for w in [h["reference"], *h["windows"]]:
        first, last = w["first"], w["last"]
        assert 90 < first <= last <= chain["step"]
        assert isclose(512000 / rate(workers, first - 1, last), w["step_ms"])
        assert set(w["dp_ms"]) == set(pairs)
        for key, data in pairs.items():
            assert isclose(
                w["dp_ms"][key], median(data[i] for i in range(first, last + 1))
            )
    windows = h["windows"][-2:]
    loss = [1 - ref / w["step_ms"] for w in windows]
    assert loss == observed["loss"] == chain["loss"]
    assert (
        (max(loss) < observed["threshold"])
        == observed["within_reference"]
        == chain["within_reference"]
    )
    return dict(
        measured=True,
        first_action=initial["action"],
        action=latest["action"],
        transport=h["transport"],
        training=h["training"],
        common=h["common"],
        windows=[[x["first"], x["last"]] for x in windows],
        tps=[512000 / w["step_ms"] for w in windows],
        loss=loss,
        threshold=observed["threshold"],
        within_reference=observed["within_reference"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--total", type=int, default=889)
    parser.add_argument(
        "--workers-only", action="store_true", help="skip the control ledger audit"
    )
    parser.add_argument("--require-review", action="store_true")
    args = parser.parse_args()
    if not __debug__ or args.workers_only and args.require_review:
        parser.error("Enable Python assertions and request compatible audit options.")
    report = audit(args.directory, total=args.total)
    if not args.workers_only:
        report["coordination"] = verify_control(args.directory, report)
        report["outer"] = verify_outer(args.directory, report)
        report["review"] = verify_review(args.directory, report, args.require_review)
    print(json.dumps(report, indent=2))
