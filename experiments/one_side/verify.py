"""Independent audit of two original executions and one resumed execution."""

from pathlib import Path
import argparse, json, sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from adapters.performance import initialization, handover
from statistics import median


def load(p):
    return json.loads(p.read_text())


def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def one(events, kind):
    (row,) = [x for x in events if x["event"] == kind]
    return row


def proof(path, original):
    data = {}
    live = {}
    for f in (path / "events").glob("*.jsonl"):
        first = lines(f)[0]
        live[first["rank"]] = first
    assert len(live) == 16
    meta = load(path / "manifest.json")
    assert meta["epoch"] == (0 if original else 1)
    for i in range(16):
        w = lines(path / f"worker-{i}.jsonl")
        layout = one(w, "layout")
        assert layout["rank"] == i and layout["model"] == "GPTModel"
        assert (
            layout["groups"]["dp"] == [i % 8, i % 8 + 8]
            and len(layout["groups"]["tp"]) == 4
            and len(layout["groups"]["pp"]) == 2
        )
        assert layout["device"] == i % 8
        assert layout["groups"]["tp"] == list(range(i // 4 * 4, i // 4 * 4 + 4))
        assert layout["groups"]["pp"] == sorted([i, i ^ 4])
        first = live[i]
        assert first["pid"] == layout["pid"] and int(first["device"]) == i % 8
        assert first["epoch"] == meta["epoch"] and first["attempt"] == meta["attempt"]
        progress = updates(w)
        n = len(progress)
        receipts = lines(path / "steps" / (first["instance"] + ".jsonl"))
        assert len(receipts) == n
        for step, evt in zip(progress, receipts, strict=True):
            assert (
                evt["kind"] == "step_end"
                and not evt["skipped"]
                and evt["iteration"] == step
            )
            assert evt["consumed_samples"] == progress[step]["samples"]
            assert all(
                evt[k] == first[k]
                for k in ("pid", "instance", "epoch", "attempt", "rank")
            )
        events = lines(path / f"collective-{i}.jsonl")
        assert len(events) == n and all(
            x["rank"] == i and x["end"] >= x["start"] for x in events
        )
        assert len({x["seq"] for x in events}) == n
        log = (
            path
            if i < 8
            else path.parents[1] / ("node-1" if original else "node-2") / path.name
        )
        raw = (log / f"rank-{i}.log").read_text()
        assert "via NET/NativeIB/" in raw and "via NET/Socket" not in raw
        data[i] = w
    return data


def updates(w):
    return {x["step"]: x for x in w if x["event"] == "update"}


def rate(work, a, b):
    by_rank = [updates(w) for w in work.values()]
    return 512e9 * (b - a) / max(r[b]["mono"] - r[a]["mono"] for r in by_rank)


def hashes(w, mark):
    row = one(w, mark)
    return row["model"], row["adamw"]


def devices(d):
    hosts = {}
    for f in (d / "events").glob("*.jsonl"):
        rows = lines(f)
        first = rows[0]
        assert first["kind"] == "process_start"
        assert (
            rows[-1]["kind"] == "process_exit"
            and rows[-1]["code"] == 0
            and rows[-1]["planned"]
        )
        assert first["rank"] not in hosts
        hosts[first["rank"]] = first["host"]
    assert len(hosts) == 16
    a, b = hosts[0], hosts[8]
    assert a != b and [hosts[i] for i in range(16)] == [a] * 8 + [b] * 8
    return a, b


def injection(d, rail):
    readers = {}
    cut = []
    changes = []
    for i in range(16):
        rows = lines(d / f"transport-{i}.jsonl")
        assert not any(
            x["event"] in {"failed", "partial_write", "inject", "rx_cq_error"}
            for x in rows
        )
        for row in rows:
            if row["event"] == "qp_readback":
                assert row["status"] in (3, 6)
                if row["status"] == 6:
                    cut.append((i, row["tx"]))
            if row["event"] == "boundary_switch":
                assert (
                    row["posted"] == row["completed"] == 40 * 32
                    and row["primary"] == rail
                )
                changes.append(row)
            if row["event"] == "close":
                readers[row["id"], i] = row
    assert len(readers) == 32
    assert all(
        x["primary"] == (i % 4)
        and x["primary_bytes"] > 0
        and x["posted"] == x["completed"]
        and x["paths"] == 4
        for (_, i), x in readers.items()
    )
    assert {x["primary"] for x in readers.values()} == {0, 1, 2, 3}
    assert sorted(set(cut)) == [(r, t) for r in (8 + rail, 12 + rail) for t in (0, 1)]
    assert len(changes) == 8 and len(set(x["id"] for x in changes)) == 4
    dist = {}
    for x in changes:
        i = x["rank"]
        end = readers[x["id"], i]
        other = readers[x["id"], x["peer"]]
        assert (
            x["primary_bytes"] == end["primary_bytes"]
            and end["backup_bytes"] == other["backup_bytes"] > 0
        )
        assert end["completed"] == end["posted"] == other["completed"]
        delta = [a - b for a, b in zip(end["hca_bytes"], x["hca_bytes"])]
        assert sum(delta) == end["backup_bytes"]
        assert (
            i >= 8
            and delta[rail] == 0
            and min(x for j, x in enumerate(delta) if j != rail) > 0
        ) or (i < 8 and delta[rail] == sum(delta))
        dist[f"{i}-{x['tx']}"] = delta
    return dist


def audit(folder, the_stay="stay1", the_stop="stop1", the_new="resume1"):
    d = Path(folder)
    for file in ("build.sha256", "plugin.sha256"):
        assert len({(d / f"result/node-{i}" / file).read_text() for i in range(3)}) == 1
    assert "PARENT_STILL_RUNNING" in (d / "control.log").read_text()
    assert "COMPLETED" in (d / "accounting.txt").read_text()
    assert (d / "job.log").read_text().count("ALL_DONE") == 3
    selected = (d / "result/selected").read_text().strip()
    if selected:
        assert selected in ("stay", "stop")
        the_stay, the_stop, the_new = (
            ("auto1", "stop2", "resume2")
            if selected == "stay"
            else ("stay2", "auto1", "resume1")
        )
    a, b, c = [d / "result/node-0" / i for i in (the_stay, the_stop, the_new)]
    hosts = devices(a)
    assert devices(b) == hosts
    moved = devices(c)
    assert moved[0] == hosts[0] and moved[1] not in hosts
    stay, stop, new = [proof(x, x != c) for x in (a, b, c)]
    total = one(stay[0], "complete")["step"]
    for i in range(16):
        assert hashes(stop[i], "saved") == hashes(stop[i], "finish")
        assert (
            hashes(stay[i], "saved")
            == hashes(stop[i], "saved")
            == hashes(new[i], "loaded")
        )
        assert hashes(stay[i], "finish") == hashes(new[i], "finish")
        assert hashes(new[i], "finish") == hashes(new[i ^ 8], "finish")
        left, old, right = map(updates, [stay[i], stop[i], new[i]])
        assert list(old) == list(range(1, 90)) and list(right) == list(
            range(90, total + 1)
        )
        assert list(left) == list(range(1, total + 1))
        for j, row in (old | right).items():
            assert (
                row["samples"] == left[j]["samples"] == 4 * j
                and row["loss"] == left[j]["loss"]
            )
        assert (
            one(stay[i], "branch")["action"] == "stay"
            and one(stop[i], "branch")["action"] == "stop"
        )
        assert one(new[i], "loaded")["step"] == 89
        assert not any(
            x["event"] in ("boundary_switch", "qp_readback", "rx_cq_error", "failed")
            for x in lines(c / f"transport-{i}.jsonl")
        )
    start = one(stop[0], "branch")["mono"]
    paused = (updates(new[0])[90]["mono"] - start) / 1e9
    tnew = (one(new[0], "complete")["mono"] - start) / 1e9
    tstay = (one(stay[0], "complete")["mono"] - one(stay[0], "branch")["mono"]) / 1e9
    layout = (one(new[0], "layout")["mono"] - start) / 1e9
    loaded = (one(new[0], "loaded")["mono"] - start) / 1e9
    assert 0 < layout < loaded < paused < tnew
    post = rate(new, 105, total)
    cont = rate(stay, 105, total)
    points = []
    for p, workers in ((a, stay), (b, stop)):
        cert = load(p / "sealed.json")
        assert (
            one(workers[0], "saved")["mono"]
            <= cert["monotonic_ns"]
            < one(workers[0], "branch")["mono"]
        )
        assert cert["source"] == hosts[1]
        assert cert["offer"]["candidate"] == moved[1]
        assert cert["offer"] == load(p / "switch-offer.json")
        assert cert["plan"] == load(p / "cm-plan.json")
        if p.name == "auto1":
            assert selected == (
                "stop" if cert["plan"]["action"] == "REPLACE" else "stay"
            )
            if selected == "stop":
                step = cert["slurm_step"]
                assert step["State"] == "RUNNING"
                assert step["StepId"] == cert["plan"]["attempt"].rsplit(".", 1)[0]
                assert (
                    cert["checked"] == list(hosts) + [moved[1]] and cert["probes"] >= 1
                )
        h = cert["health"]
        assert len(h["repairs"]) == 4 and h["common"] == 89
        (rail,) = {x["primary"] for x in h["repairs"]}
        traffic = injection(p, rail)
        info = cert["benefit"]
        if "handover" in info:
            start_row = next(
                e
                for f in (p / "events").glob("*.jsonl")
                if (e := lines(f)[0])["rank"] == 0
            )
            assert info["init_s"] == initialization(
                start_row, one(workers[0], "layout")
            )
            timing = handover(cert["offer"], info["init_s"])
            assert (
                timing.typical == info["pause_s"]
                and timing.slow == info["handover"]["slow"]
            )

        assert abs(info["rates"]["current"] - rate(workers, 57, 89)) < 0.01
        assert abs(info["rates"]["before"] - rate(workers, 16, 40)) < 0.01
        assert info.get("remaining_tokens", (total - 89) * 512) == (total - 89) * 512
        if cert["plan"]["action"] == "REPLACE":
            assert cert["plan"]["target"] == [moved[0]] * 8 + [moved[1]] * 8
        projection = cert.get("projected") or {}
        forecast = projection.get("rate")
        estimate_s = projection.get("saved_s")
        if forecast:
            assert (
                abs(
                    forecast
                    - info["rates"]["before"]
                    * median(
                        x["after_tps"] / x["before_tps"]
                        for x in cert["offer"]["history"]
                    )
                )
                < 1e-6
            )
            assert (
                abs(
                    estimate_s
                    - (
                        (total - 89)
                        * 512
                        * (1 / info["rates"]["current"] - 1 / forecast)
                        - info["pause_s"]
                    )
                )
                < 1e-6
            )
            if info.get("saved_s") is not None:
                assert abs(estimate_s - info["saved_s"]) < 1e-6
        points.append(
            dict(
                attempt=cert["plan"]["attempt"],
                phase=p.name,
                decision=cert["plan"]["action"],
                reason=info["verdict"],
                before_tps=info["rates"]["before"],
                current_tps=info["rates"]["current"],
                estimate_tps=forecast,
                actual_error_pct=100 * (forecast / post - 1) if forecast else None,
                expected_gain_s=estimate_s,
                error_s=(
                    (estimate_s - (tstay - tnew)) if estimate_s is not None else None
                ),
                correct=(cert["plan"]["action"] == "REPLACE") == (tstay > tnew),
                traffic=traffic,
            )
        )
    profile = load(b / "sealed.json")["offer"]["profile"]
    first = next(
        e for f in (c / "events").glob("*.jsonl") if (e := lines(f)[0])["rank"] == 0
    )
    restart_init = initialization(first, one(new[0], "layout"))
    prior = dict(
        restart_init_s=restart_init,
        profile=profile,
        trio=[*hosts, moved[1]],
        kind="replacement",
        attempt=points[1]["attempt"],
        before_tps=points[1]["before_tps"],
        after_tps=post,
        pause_s=tnew - (total - 89) * 512 / post,
    )
    return dict(
        selected=selected or None,
        step=(d / "step.id").read_text().strip(),
        hosts=hosts,
        restored=moved,
        total=total,
        to_layout_s=layout,
        layout_to_loaded_s=loaded - layout,
        loaded_to_update_s=paused - loaded,
        first_update_s=paused,
        stay_s=tstay,
        switch_s=tnew,
        actual_gain_s=tstay - tnew,
        stay_steady_tps=cont,
        replacement_steady_tps=post,
        predictions=points,
        history=prior,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("runs", nargs="*")
    args = p.parse_args()
    out = audit(args.folder, *args.runs)
    print(json.dumps(out, indent=2))
