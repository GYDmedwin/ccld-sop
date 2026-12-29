"""Reconcile real worker receipts, the Job ledger and isolated allocation RPCs."""

from pathlib import Path
from statistics import median
import json
import math
import sys

from adapters.megatron_elastic import digest, original_index, pieces
from adapters.performance import completed, handover
from experiments.elastic_mega.return_history import profile
from experiments.elastic_mega.verify import load, lines, check_phase


def one(rows, event):
    (x,) = [row for row in rows if row["event"] == event]
    return x


def check_impacts(root, rpc, attempt, replaced):
    """Compare verified operations, their originating ledgers and site receipts."""
    bound = [x["args"] for x in rpc if x["op"] == "bind"]
    # Older archives did not bind until the first local restart had finished.
    assert bound in ([[attempt, 1]], [[attempt, 0], [attempt, 1]])
    sent = [x["args"][0] for x in rpc if x["op"] == "impact"]
    expected = [("job", "proof.json", "shrink")]
    if replaced:
        expected.append(("resumed", "return-proof.json", "replace"))
    outcomes = {}
    for epoch, (folder, path, action) in enumerate(expected):
        proof = load(root / path)
        updates = lines(root / folder / "job-impact.jsonl")
        row = updates[0]
        assert row["attempt"] == attempt and row["epoch"] == epoch == proof["epoch"] - 1
        assert row["operation"] == proof["request"] and row["action"] == action
        assert row["result"] == "resumed" and row["basis"] == proof["loaded"]
        assert row["common"] == proof["first"] and proof["digests_checked"]
        if [attempt, epoch] in bound:
            for rev, item in enumerate(updates, 1):
                assert item == sent.pop(0) and item["revision"] == rev
                assert all(
                    item[k] == row[k]
                    for k in (
                        "operation",
                        "attempt",
                        "epoch",
                        "action",
                        "basis",
                        "result",
                    )
                )
            assert load(root / folder / "job-impact-sent.json") == len(updates)
            outcomes[action] = "accepted"
        else:
            outcomes[action] = "local_only"
    assert not sent
    return outcomes


def continuity(root, chain, rpc, attempt, workers, last):
    """Cross-check actual work, the advisory stream and the private site mailbox."""
    import hashlib

    origin = one(chain, "shrunk")
    config = one(chain, "initial")["config"]
    durations = [max(t) for t in zip(*(r["timings"] for r in workers))]
    reference = median(durations[4 : config["save"]]) * 1000
    assert reference == origin["reference_ms"]
    n, threshold = origin["window"], origin["threshold"]
    job = one(chain, "initial")["private"]["job"]
    site = root / "slurm" / "site"
    desk = load(site / "desk.json")
    status = load(site / "status.json")
    assert status["observed"] and not status["pending"]["dispatch"]
    sent = [x["args"][0] for x in rpc if x["op"] == "impact"]
    assert sent
    records = [
        line.split(" record=")[1].split("SOP3:IMPACT:")[1].split("/")
        for line in (root / "slurm/controller.log").read_text().splitlines()
        if "SOP_SITE IMPACT " in line
    ]
    assert len(records) == len(sent)
    notices = {k: v for k, v in desk["deliveries"].items() if v["kind"] == "impact"}
    previous = None
    expected = set()
    for record, row in zip(records, sent):
        assert record == [
            "-" if row[k] is None else str(row[k])
            for k in (
                "attempt",
                "epoch",
                "revision",
                "observed_ns",
                "operation",
                "action",
                "result",
                "basis",
                "common",
                "performance",
                "loss_bp",
                "rail",
                "check",
                "high_water",
                "previous",
            )
        ]
        key = f"{job}/{attempt}/{row['epoch']}/{row['operation']}/{row['revision']}/user/impact"
        silent = (
            previous
            and previous["operation"] == row["operation"]
            and previous["common"] == row["high_water"] < row["common"]
            and previous["performance"] == row["performance"]
        )
        previous = row
        if silent:
            assert key not in notices
            continue
        expected.add(key)
        notice = notices[key]
        assert notice["route"] in ("inbox", "slurm")
        if notice["route"] == "inbox":
            file = (
                site
                / "inbox/user"
                / job
                / (hashlib.sha256(key.encode()).hexdigest() + ".json")
            )
            assert load(file) == dict(notice, route="pending")
        text = notice["text"]
        label = (
            "Caught up to" if row["common"] >= row["high_water"] else "Replaying up to"
        )
        assert f"{label} step {row['high_water']}." in text
        assert (
            dict(stable="within range", degraded="fell by", pending="not yet")[
                row["performance"]
            ]
            in text
        )

    assert set(notices) == expected
    result = dict(
        reference_ms=reference,
        window=n,
        threshold=threshold,
        private_job=job,
        site=status,
        updates=[],
        receipts={
            k: sum(v["route"] == k for v in notices.values())
            for k in ("inbox", "slurm")
        },
    )
    prior = None
    for epoch, (action, phase, high) in enumerate(
        [
            ("shrink", "new", workers[0]["steps"][-1]["iteration"]),
            ("replace", "full", last),
        ]
    ):
        if not (root / phase).exists():
            break
        progress = lines(root / phase / "updates.jsonl")
        times = {x["step"]: max(r[1] for r in x["members"]) * 1000 for x in progress}
        rows = [x for x in sent if x["action"] == action]
        op = rows[0]["operation"]
        start = rows[0]["basis"]
        key = f"{job}/{attempt}/{epoch}/IMPACT/{op}"
        case = desk["cases"][key]
        assert case["revision"] == len(rows) and case["first"] == start + 1
        assert case["common"] == rows[-1]["common"]
        assert case["performance"] == rows[-1]["performance"]
        assert case["high_water"] == high
        if prior and prior["performance"] != "stable":
            assert case["previous"] == prior["id"]
            if case["performance"] == "stable" and "caught_at" in case:
                assert prior["resolved_by"] == op
        prior = case
        steps = []
        observed = None
        for row in rows:
            i = row["common"]
            assert row["high_water"] == high and i in times
            assert row["previous"] == case["previous"]
            marker = (i >= high, row["performance"], i > high)
            assert observed != marker
            entry = dict(
                step=i, samples=i * config["batch"], performance=row["performance"]
            )
            if row["performance"] != "pending" and (
                not observed or marker[1] != observed[1]
            ):
                assert i - 2 * n >= start + 1
                windows = [
                    sum(times[j] for j in range(end - n + 1, end + 1)) / n
                    for end in (i - n, i)
                ]
                losses = [1 - reference / t for t in windows]
                if row["performance"] == "stable":
                    assert max(losses) < threshold and row["loss_bp"] is None
                else:
                    assert (
                        min(losses) >= threshold
                        and abs(row["loss_bp"] - min(losses) * 10000) < 1.001
                    )
                entry.update(means_ms=windows, loss_pct=[100 * v for v in losses])
            observed = marker
            steps.append(entry)
        caught = next((x["common"] for x in rows if x["common"] >= high), None)
        assert case.get("caught_at") == caught
        if origin.get("report_advance") and max(times) > high:
            assert case["advanced_at"] == next(
                x["common"] for x in rows if x["common"] > high
            )
        assert (caught is not None) == (max(times) >= high)
        result["updates"].append(
            dict(
                action=action,
                operation=op,
                previous=case["previous"],
                resolved_by=case.get("resolved_by"),
                loaded=start,
                old_last=high,
                old_samples=high * config["batch"],
                first=case["first"],
                caught_confirmed=caught,
                net_new=next((i for i in times if i > high), None),
                advance_confirmed=case.get("advanced_at"),
                final_step=max(times),
                median_warm_ms=median(list(times.values())[1:]),
                revisions=steps,
            )
        )
    assert len(result["updates"]) == sum(
        r["kind"] == "IMPACT" for r in desk["cases"].values()
    )
    return result


def verify(run):
    outer = (run / "control.log").read_text()
    assert (run / "outer.exit").read_text().strip() == "0"
    assert "STEP_EXIT=0" in outer and "PARENT_STILL_RUNNING" in outer
    assert (run / "job.log").read_text().count("ALL_DONE") == 3
    nodes = [run / "result" / f"node-{i}" for i in range(3)]
    root = nodes[0]
    chain = lines(root / "chain.jsonl")
    rpc = lines(root / "slurm" / "rpc.jsonl")
    assert all("error" not in x for x in rpc)
    ledger = root / "resumed" / "capacity.jsonl"
    cap = lines(ledger) if ledger.exists() else []
    init = one(chain, "initial")
    cfg = init["config"]
    hosts = list(init["map"])
    attempt = load(root / "old" / "command.json")["attempt"]
    assert attempt + "|COMPLETED|" in (run / "accounting.txt").read_text()
    fault = load(nodes[1] / "old" / "unavailable.json")
    assert fault["code"] == -9 and fault["host"] == hosts[1]
    old, workers, _ = check_phase(nodes, "old", attempt)
    assert workers[fault["rank"]]["pid"] == fault["pid"]
    progress = lines(root / "new" / "updates.jsonl")
    last = progress[-1]["step"]
    reduced, small, _ = check_phase(nodes, "new", attempt, until=last)
    assert (
        old["epoch"] == 0
        and reduced["epoch"] == 1
        and len(small) == 12
        and len(workers) == 16
    )
    assert (fault["host"], fault["device"]) not in set(
        zip(reduced["hosts"], reduced["devices"])
    )
    assert reduced["checkpoint"] == cfg["save"]
    lag = cfg.get("straggler_ms", 0)
    if lag:
        log = (nodes[1] / "new/worker-11.log").read_text()
        assert f"straggler_ms 11 {hosts[1]} {lag}" in log.splitlines()
        assert all(t >= lag / 1000 for t in small[-1]["timings"])
    assert reduced["partition"]["name"] == "dp3-tp2-pp2"
    base = cfg["save"]
    proof = load(root / "proof.json")
    assert (
        proof["first"] == base + 1 and proof["digests_checked"] and proof["epoch"] == 1
    )
    index = [w["saved"]["digest"] for w in workers[:8]]
    assert index == [w["saved"]["digest"] for w in workers[8:]]
    for i, row in enumerate(small):
        assert row["loaded"] == digest([index[k] for k in pieces(4, 2, 2, i)])
    saves = {base: index}
    assert [x["step"] for x in progress] == list(range(base + 1, last + 1))
    for update in progress:
        i = update["step"]
        for r, (receipt, duration, parts) in enumerate(update["members"]):
            assert (
                receipt == small[r]["steps"][i - base - 1]
                and duration == small[r]["timings"][i - base - 1]
            )
            assert bool(parts) == ((i - base) % cfg["interval"] == 0)
        if parts:
            saves[i] = original_index([v[2] for v in update["members"]], 4, 2, 2, 3)
    for step, shards in saves.items():
        doc = load(root / "new" / f"index-{step}.json")
        assert doc["shards"] == shards and doc["identity"] == digest(
            [dict(attempt=attempt, epoch=1), step, cfg["batch"], 4, 2, shards]
        )
    first = next((x for x in cap if x["event"] == "ask"), None)
    if first:
        assert first["common"] > base and first["request"]["epoch"] == 1
    else:
        # Shrinking can also improve throughput. Require positive evidence
        # for this outcome rather than accepting a missing resource log.
        assert not cap and not any(
            x["op"] in ("quote", "move", "readback", "release", "acknowledge")
            for x in rpc
        )
        last_decision = [e for e in chain if e["event"] == "decision"][-1]
        benefit = last_decision["benefit"]
        assert last_decision["plan"] == "CONTINUE"
        assert benefit["verdict"] == "no_training_loss"
        assert benefit["rates"]["current"] >= benefit["rates"]["before"]
    bids = [x for x in cap if x["event"] in ("move", "refresh")]
    for bid in bids:
        w = bid["work"]
        i = w["update"]
        assert i == bid["common"] and w["remaining"] == cfg["end"] - i
        assert w["replay"] == i - max(k for k in saves if k <= i)
        assert bid["request"]["minimum"] == 0 and bid["request"]["target"] == 1
    assert all(x["op"] != "submit" for x in rpc)
    complete = one(chain, "complete")
    assert (
        complete["common"] == cfg["end"]
        and complete["samples"] == cfg["end"] * cfg["batch"]
    )
    site = load(root / "slurm/final.json")
    assert sorted(site["job"][1]) == sorted(complete["nodes"])
    result = dict(
        attempt=attempt,
        goal=cfg["end"],
        batch=cfg["batch"],
        failed_rank=fault["rank"],
        resumed=proof["first"],
        first_ask=first["common"] if first else None,
        unknown_eta=any(x["event"] == "conditional" for x in cap),
        pause_s=one(chain, "shrunk")["pause_s"],
        bids=len(bids),
        last_reduced=last,
        final_world=complete["world"],
        samples=complete["samples"],
    )
    if "reference_ms" in one(chain, "shrunk"):
        result["continuity"] = continuity(root, chain, rpc, attempt, workers, last)
    if not first:
        result["no_bid"] = benefit
    deliveries = [x for x in cap if x["event"] == "move_delivery"]
    releases = [x for x in rpc if x["op"] == "release"]
    acknowledgements = [x for x in rpc if x["op"] == "acknowledge"]
    result["impacts"] = check_impacts(root, rpc, attempt, bool(acknowledgements))
    assert len(deliveries) == len(releases)
    assert all(x["request"]["epoch"] == 1 for x in bids)
    assert all(x["args"][0]["minimum"] == 0 for x in rpc if x["op"] == "move")
    assert (
        (root / "inputs.sha256").read_bytes()
        == (nodes[1] / "inputs.sha256").read_bytes()
        == (nodes[2] / "inputs.sha256").read_bytes()
    )
    assert all(
        (node / "build.sha256").read_bytes() == (root / "build.sha256").read_bytes()
        for node in nodes
    )
    assert all(
        update["mono"] < later["mono"] for update, later in zip(progress, progress[1:])
    )
    assert load(root / "resumed" / "manifest.json")["epoch"] == 1
    result["at_shrink_ms"] = (
        median(max(x) for x in list(zip(*(r["timings"] for r in small)))[4:]) * 1000
    )
    result["bid_history"] = [
        dict(
            step=x["common"],
            checkpoint=x["common"] - x["work"]["replay"],
            net_s=x["typical_net_s"],
        )
        for x in bids
    ]
    for x in chain:
        if x["event"] == "ready":
            assert not x["reading"]["kfd"] and max(x["reading"]["vram_mib"]) < 32
    result["decisions"] = []
    assert len({x["receipt"]["request"] for x in deliveries}) == len(deliveries)
    for grant, release in zip(deliveries, releases):
        req = grant["receipt"]["request"]
        owned = [b for b in bids if b["request"]["request_id"] == req]
        assert owned[0]["mono"] < grant["mono"] and grant["common"] > owned[0]["common"]
        assert release["args"][0]["request_id"] == req
        (read,) = [
            e for e in rpc if e["op"] == "readback" and e["result"]["request"] == req
        ]
        assert (
            read["result"]["status"] == "DELIVERED"
            and read["result"]["new_host"] == "v0003"
        )
        assert (
            grant["receipt"]["new_host"] == hosts[2]
            and read["end"] < grant["mono"] < release["start"]
        )
        i = grant["common"]
        latest = max(k for k in saves if k <= i)
        entry = dict(
            requested=owned[0]["common"],
            received=i,
            checkpoint=latest,
            redo=i - latest,
            first_saved_s=owned[0]["typical_net_s"],
            reply_delay_s=(grant["mono"] - read["end"]) / 1e9,
        )
        if grant.get("checked"):
            (lookup,) = [
                x
                for x in rpc
                if x["op"] == "lookup_delivery"
                and x["args"][0] == release["args"][0]
                and x["result"]
                and all(
                    x["result"][field] == read["result"][field]
                    for field in ("status", "request", "new_host", "allocation")
                )
            ]
            assert read["end"] <= lookup["start"] < lookup["end"] <= grant["mono"]
            entry["receipt_source"] = "lookup"
            assert any(
                row["event"] == "delivery_checked"
                and row["receipt"] == grant["receipt"]
                and lookup["end"] <= row["mono"] < grant["mono"]
                for row in chain
            )
        result["decisions"].append(entry)
        assert any(
            x["op"] == "status"
            and x["result"] == "OFFER"
            and x["args"][0]["request_id"] == req
            and x["end"] < read["start"]
            for x in rpc
        )
        assert any(
            x["event"] == "ready"
            and x["node"] == hosts[2]
            and x["mono"] < grant["mono"]
            for x in chain
        )
        assert owned[0]["common"] < latest <= i
        entry.update(
            wait_steps=i - owned[0]["common"],
            wait_s=(grant["mono"] - owned[0]["mono"]) / 1e9,
            release_delay_s=(release["end"] - grant["mono"]) / 1e9,
        )
        if release["args"][1] == "v0002":
            approved = one(cap, "approved")
            assert (
                approved["request"] == req
                and approved["benefit"]["from_step"] == latest
            )
            assert approved["benefit"]["saved_s"] > 0
            full, rows, _ = check_phase(nodes, "full", attempt)
            assert (
                full["request"] == req
                and full["epoch"] == 2
                and full["checkpoint"] == latest
            )
            assert full["hosts"] == [hosts[0]] * 8 + [hosts[2]] * 8
            assert full["groups"] == old["groups"] and full["devices"] == old["devices"]
            assert full["shards"] == saves[latest]
            final_progress = lines(root / "full" / "updates.jsonl")
            assert [x["step"] for x in final_progress] == list(
                range(latest + 1, cfg["end"] + 1)
            )
            for update in final_progress:
                number = update["step"]
                assert len(update["members"]) == 16
                for r, (receipt, duration, parts) in enumerate(update["members"]):
                    assert (
                        receipt == rows[r]["steps"][number - latest - 1]
                        and duration == rows[r]["timings"][number - latest - 1]
                    )
                    assert bool(parts) == ((number - latest) % cfg["interval"] == 0)
                if parts:
                    idx = original_index([v[2] for v in update["members"]], 4, 2, 4, 2)
                    assert idx == load(root / "full" / f"index-{number}.json")["shards"]
            assert (
                full["partition"]["checkpoint_id"]
                == load(root / "new" / f"index-{latest}.json")["identity"]
            )
            assert final_progress[0]["mono"] > release["end"]
            assert full["partition"]["consumed_samples"] == latest * cfg["batch"]
            assert all(
                row["loaded"] == digest([saves[latest][j % 8]])
                for j, row in enumerate(rows)
            )
            check = one(cap, "resumed")
            assert check["proof"] == load(root / "return-proof.json")
            assert (
                check["proof"]["first"] == latest + 1
                and check["proof"]["digests_checked"]
            )
            (ack,) = acknowledgements
            assert (
                ack["args"][0]["failed"] == 8
                and ack["result"] == f"VERIFIED:{req}:v0003"
            )
            assert (
                grant["mono"]
                < approved["mono"]
                < check["mono"]
                < ack["start"]
                < release["start"]
            )
            assert complete["world"] == 16 and complete["epoch"] == 2
            entry.update(
                action="restore",
                first=latest + 1,
                net_s=approved["benefit"]["saved_s"],
                pause_s=(check["mono"] - approved["mono"]) / 1e9,
                actual_replay=last - latest,
                after_ms=median(
                    max(x) for x in list(zip(*(r["timings"] for r in rows)))[4:]
                )
                * 1000,
            )
        else:
            assert release["args"][1] == "v0003"
            assert any(x["event"] == "abandon" and x["request"] == req for x in cap)
            assert not acknowledgements
            rejected = one(cap, "abandon")
            assert (
                not (root / "new" / "retire").exists()
                and not (root / "new" / "stop.json").exists()
            )
            assert rejected["common"] == i
            entry.update(action="return_unused", reason=rejected["benefit"]["verdict"])
        report = (
            approved["benefit"] if entry["action"] == "restore" else rejected["benefit"]
        )
        assert (
            report["from_step"] == latest
            and report["redo_now_tokens"] == (i - latest) * report["tokens_per_update"]
        )
        unit = cfg["batch"] * cfg["sequence"]
        assert report["tokens_per_update"] == unit
        here = unit / report["rates"]["current"]
        there = unit / report["forecast"]["typical"]
        stay = (cfg["end"] - i) * here
        assert math.isclose(report["stay_s"], stay) and report["ready_in_s"] == 0
        if report["verdict"] == "too_late":
            # The live comparison stops before forecasting when the pause
            # alone consumes the entire remaining budget.
            assert entry["action"] == "return_unused" and stay <= report["pause_s"]
            assert all(
                report[k] is None
                for k in ("required_tps", "switch_s", "saved_s", "conservative_saved_s")
            )
            entry["remaining_s"] = stay
        else:
            assert math.isclose(
                stay - report["pause_s"] - (cfg["end"] - latest) * there,
                report["saved_s"],
            )
            assert (report["saved_s"] > 0) == (entry["action"] == "restore")
        costs = [x for x in chain if x["event"] == "handover_cost"]
        if costs and "history" in costs[0]:
            (cost,) = costs
            assert cost["profile"] == profile(cfg, hosts)
            offer = dict(cost, attempt=attempt)
            expected = handover(offer, None)
            assert expected.method == report["handover"]["method"] == "history"
            assert expected.typical == report["pause_s"]
            entry["cost_attempts"] = [x["attempt"] for x in completed(offer)]
        entry.update(
            net_s=report["saved_s"],
            current_ms=1000 * here,
            predicted_ms=1000 * there,
            estimated_pause_s=report["pause_s"],
        )
        returned = release["args"][1]
        (checked,) = [
            x
            for x in rpc
            if x["op"] == "result"
            and x["args"][0] == returned
            and x["start"] > release["end"]
        ]
        assert checked["args"][-1] is True and checked["result"] == "SOP2/READY/0"
        # A pre-grant check of the same node must not count as its return check.
        (ticket,) = [
            x
            for x in rpc
            if x["op"] == "check"
            and x["args"] == [returned]
            and release["end"] < x["start"] < x["end"] < checked["start"]
        ]
        assert checked["args"] == [returned, ticket["result"], True]
        (ready,) = [
            x
            for x in chain
            if x["event"] == "ready"
            and init["map"][x["node"]] == returned
            and x["round"] == ticket["result"]
            and x["mono"] > checked["end"]
        ]
        devices = ready["reading"]
        assert ready["reply"] == checked["result"]
        assert len(devices["vram_mib"]) == 8 and len(devices["ports"]) == 4
        assert all(p["state"] == "4: ACTIVE" for p in devices["ports"].values())
        if release is releases[-1]:
            assert sorted(complete["nodes"]) == sorted(release["args"][2])
            free = site["nodes"][returned]
            assert free["State"] == "IDLE" and free["GresUsed"] == "gpu:0"
            assert free["Comment"] == checked["result"]
    if not acknowledgements:
        assert complete["world"] == 12 and complete["epoch"] == 1 and last == cfg["end"]
        assert not (root / "full").exists()
    active = "expanded" if acknowledgements else "resumed"
    final = load(root / active / "cm-status.json")["step_evidence"]
    assert final["common_update"] == cfg["end"] and not final["issue"]
    assert final["consumed_samples"] == complete["samples"]
    return result


def compare(early, late):
    """Compare actual elapsed intervals, using only the retained host clock per run."""
    a, b = verify(early), verify(late)
    (one_a,) = a["decisions"]
    (one_b,) = b["decisions"]
    assert one_a["action"] == "restore" and one_b["action"] == "return_unused"
    assert (
        one_a["received"] < one_b["received"]
        and one_a["reply_delay_s"] < one_b["reply_delay_s"]
    )
    assert a["failed_rank"] == b["failed_rank"]
    assert a["unknown_eta"] and b["unknown_eta"]
    active, kept = (p / "result" / "node-0" for p in (early, late))
    for name in ("inputs.sha256", "build.sha256"):
        assert (active / name).read_bytes() == (kept / name).read_bytes()
    original = [load(root / "old" / "command.json") for root in (active, kept)]
    assert original[0]["config"] == original[1]["config"]

    def times(folder):
        return {e["step"]: e["mono"] for e in lines(folder / "updates.jsonl")}

    small, full, only = (
        times(active / "new"),
        times(active / "full"),
        times(kept / "new"),
    )
    begin = a["resumed"]
    end = a["goal"]
    cut = one_a["received"]
    stay = (only[end] - only[cut]) / 1e9
    switch = (full[end] - small[cut]) / 1e9
    gain = stay - switch
    # No second copy was launched in the late run. This comparison borrows
    # the observed full-size suffix from the other run and is only a replay.
    final = one_b["received"]
    restart = one_b["checkpoint"]
    late_stay = (only[end] - only[final]) / 1e9
    late_estimate = one_a["pause_s"] + (full[end] - full[restart]) / 1e9
    return dict(
        early=a["attempt"],
        delayed=b["attempt"],
        common_goal=end,
        remaining_from=cut,
        observed_early_s=switch,
        observed_delayed_s=stay,
        paired_saved_s=gain,
        predicted_saved_s=one_a["net_s"],
        prediction_minus_paired_s=one_a["net_s"] - gain,
        from_resumed_early_s=(full[end] - small[begin]) / 1e9,
        from_resumed_delayed_s=(only[end] - only[begin]) / 1e9,
        late_step=final,
        late_observed_stay_s=late_stay,
        late_replay_switch_s=late_estimate,
        late_replay_saved_s=late_stay - late_estimate,
    )


if __name__ == "__main__":
    paths = list(map(Path, sys.argv[1:]))
    answer = verify(*paths) if len(paths) == 1 else compare(*paths)
    print(json.dumps(answer, indent=2, allow_nan=False))
