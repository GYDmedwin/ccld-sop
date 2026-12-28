"""Recover each dispatch from its causal prefix, then open the later PASS receipts."""

import argparse, csv, io, json
from pathlib import Path
from statistics import mean
from experiments.eta.config import WAVES, ARMS, inputs
from experiments.eta.package import extend
from experiments.e0.verify import (
    ROOT,
    WIDTH,
    BATCH,
    JOBS,
    WINDOW,
    MS,
    get,
    records,
    grouped,
    stream,
    reference,
    calibration,
    audited_group,
    wave,
    summarize,
    seconds,
    priced_gain,
)
from experiments.q32.verify import (
    incremental_steps,
    pair,
    ordinary,
    rows as read_log,
    target,
)

OUT = ROOT.parent / "outputs/CCLD-ETA"
ORDER = {"forward": ARMS, "reverse": ARMS[::-1]}


def forecast(prefix, at, node):
    # In these traces there are only two spares. A CLOCK START follows a
    # native verified release. A REVIEW with its own deadline takes priority.
    last = None
    starts = {}
    for x in records(prefix, "return_clock"):
        n = x["node"]
        if x["event"] == "start":
            starts[n] = int(x["ms"])
        else:
            start = starts.pop(n)
            if x["event"] == "pass":
                last = int(x["ms"]) - start
    candidates = []
    for n in ("v0009", "v0010", "v0002"):
        states = [x for x in records(prefix, "state") if x["node"] == n]
        if (
            n == node
            or not states
            or states[-1]["after"] not in ("SUSPECT", "CHECKING")
        ):
            continue
        tail = prefix.rsplit("SOP_ASYNC state node=" + n + " ", 1)[1]
        reviews = [x for x in records(tail, "review") if x["node"] == n]
        if reviews:
            due, source = int(reviews[-1]["due_ms"]), "review"
        elif last and n in starts:
            due, source = starts[n] + last, "history"
        else:
            continue
        if 0 < due - at < 12000:
            candidates.append((due - at, n, source))
    return min(candidates, default=(0, "none", "none"))


def delayed(prefix, at, delta, hist, cap):
    if not delta:
        return 0, 0
    price = records(prefix, "price")[-1]
    work = {
        k: int(price[v])
        for k, v in zip(
            ("remaining", "replay", "fast_us", "stay_us", "pause_ms"),
            ("left", "redo", "fast_us", "stay_us", "pause"),
        )
    }
    rest = 12000 - delta
    return (
        incremental_steps(rest, at + delta, int(price.get("basis_ms", price["ms"])), work),
        min(cap, max(0, rest - hist["boot_ms"]) * 1000 // hist["ordinary_us"]),
    )


def choices(arm, ctrl, ids, hist, log, cfg, begin, arrivals):
    if records(ctrl, "orders"):
        # Current joint runs use the live baseline (fresh checkpoints, mode 0).
        # Validate both projected orders but keep them out of forecast errors.
        from experiments.eta_live.verify import decisions

        assert arm == "joint" and not records(ctrl, "forecast")
        return decisions("fF", ctrl, ids, hist, log, cfg, begin, arrivals)
    label = {v: k for k, v in ids.items()} | {"0": None}
    choices = []
    for x in records(ctrl, "compare"):
        at = int(x["ms"])
        node = x["node"]
        a, b, pick = (label[x[k]] for k in ("move", "ordinary", "winner"))
        assert int(x["ready"]) > int(x["guard"]) and int(x["window"]) == 12000
        cap = cfg["arrivals"][b][1] if b else 0
        work = min(cap, max(0, 12000 - hist["boot_ms"]) * 1000 // hist["ordinary_us"])
        gain = priced_gain(ctrl, log, x, hist, cap) if a else 0
        assert a in (None, "a") and int(x["gain"]) == gain and int(x["work"]) == work
        assert not b or arrivals[b] // MS <= at
        default = a if gain > work else b
        y = dict(
            s=seconds(at * MS - begin),
            node=node,
            move=a,
            ordinary=b,
            gain=gain,
            work=work,
            baseline=default,
            winner=pick,
            protected=int(x["guard"]),
        )
        expected = default
        if gain and work and int(x["ready"]) == 1 + int(x["guard"]):
            marker = f"SOP_ASYNC forecast ms={at} node={node} "
            prefix, after = ctrl.split(marker)
            (f,) = records(marker + after.splitlines()[0], "forecast")
            assert int(f["mode"]) == int(arm == "eta")
            eta, n, source = forecast(prefix, at, node)
            assert (int(f["eta"]), f["next"], f["source"]) == (eta, n, source)
            g, w = delayed(prefix, at, eta, hist, cap)
            assert (int(f["move_later"]), int(f["work_later"])) == (g, w)

            def decide(move_later, ordinary_later):
                diff = (gain - move_later) - (work - ordinary_later)
                return default if not diff else (a if diff > 0 else b)

            y["forecast_pick"] = decide(g, w)
            if arm == "eta":
                expected = y["forecast_pick"]
            assert f["baseline"] == ids[default] and f["chosen"] == ids[expected]
            # Only now look beyond the decision. A forecast has no authority.
            actual = None
            if eta:
                passed = next(
                    x
                    for x in records(after, "return_clock")
                    if x["node"] == n and x["event"] == "pass"
                )
                actual = int(passed["ms"]) - at
                assert actual >= 0
                assert any(
                    x["node"] == n and 0 <= int(x["ms"]) - int(passed["ms"]) <= 5
                    for x in records(after, "refill")
                )
                later = [x for x in records(after, "compare") if x["node"] == n]
                assert later and int(later[0]["ms"]) >= int(passed["ms"])
                # Diagnostic only. Hold the quote fixed, replace just ETA with
                # observed PASS. If A actually waited, also read the last price
                # it published *before* PASS. Neither is an input to dispatch.
                ag, aw = delayed(prefix, at, actual, hist, cap)
                y["observed_time_pick"] = decide(ag, aw)
                y["observed_time_move_later"] = ag
                y["observed_time_work_later"] = aw
                if pick == b:
                    until_pass = ctrl.split(
                        "SOP_ASYNC return_clock node="
                        + n
                        + " event=pass ms="
                        + passed["ms"],
                        1,
                    )[0]
                    last = records(until_pass, "price")[-1]
                    assert int(last["ms"]) <= int(passed["ms"])
                    assert last["request"] == records(prefix, "price")[-1]["request"]
                    rg, rw = delayed(until_pass, at, actual, hist, cap)
                    y["refreshed_cp"] = int(last["step"]) - int(last["redo"])
                    y["refreshed_move_later"] = rg
                    y["refreshed_pick"] = decide(rg, rw)
            price = records(prefix, "price")[-1]
            # Quantify staleness separately from the time prediction.
            quoted_step = int(price["step"])
            quoted_cp = quoted_step - int(price["redo"])
            elapsed = (at + eta - int(price.get("basis_ms", price["ms"]))) * 1000 // int(price["stay_us"])
            y.update(
                quoted_step=quoted_step,
                quoted_cp=quoted_cp,
                late_replay_if_static=elapsed + int(price["redo"]) if eta else None,
                next=n,
                source=source,
                eta_ms=eta or None,
                observed_ms=actual,
                move_later=g,
                ordinary_later=w,
                move_loss=gain - g,
                ordinary_loss=work - w,
            )
        assert expected == pick
        if pick == "a":
            assert any(
                r["status"] == "OFFER" and r["node"] == node
                for r in grouped(ctrl, "decision", ids[pick])
            )
        else:
            assert any(
                int(r["ms"]) == at and r["node"] == node
                for r in grouped(ctrl, "lend", ids[pick])
            )
        choices.append(y)
    assert len(records(ctrl, "forecast")) == sum("source" in c for c in choices)
    return choices


def observe_pair(folder, run, ref):
    """Net A+D over the scheduler's own 12 s horizon, including replay loss."""
    (x,) = [r for r in run["decisions"] if r["move"] and r["ordinary"]]
    assert x["move"] == "a" and x["ordinary"] == "d"
    begin = get(folder / "window.json")["start_ns"]
    first = next(
        r
        for r in records((folder / "controller.log").read_text(), "compare")
        if r["move"] != "0" and r["ordinary"] != "0"
    )
    at = int(first["ms"]) * MS
    end = at + 12000 * MS
    old = pair(folder / "a", ref)
    initial = sum(t <= at for t in old.values())
    final = old.copy()
    if run["optional"]["changed"]:
        cp = get(folder / "a/cm-plan.json")["from_step"]
        assert max(old) - cp == run["optional"]["replayed"]
        x["used_checkpoint"] = cp
        final.update(pair(folder / "a/next", ref))
    assert len(final) == 360 and seconds(at - begin) == x["s"]
    normal = ordinary(folder / "d", ref)
    assert at < normal[0]
    x["net_a_12s"] = sum(t <= end for t in final.values()) - initial
    x["net_d_12s"] = sum(t <= end for t in normal)
    x["pair_12s"] = x["net_a_12s"] + x["net_d_12s"]
    # Keep the fixed E0 window separate from the controller's horizon.
    # Check whether all other jobs already ended before this choice.
    events = read_log(folder / "events.jsonl")
    last_other = max(target(events, "finished", j)["mono"] for j in "hcb")
    x["others_finished_s"] = seconds(last_other - begin)
    x["a_at_choice"] = initial
    x["pair_to_window"] = run["steps"]["a"] + run["steps"]["d"] - initial
    if run["name"] in ("tail", "review"):
        assert last_other <= at < begin + WINDOW * 1000 * MS
    ctrl = (folder / "controller.log").read_text()
    (grant,) = grouped(ctrl, "lend", run["ids"]["d"])
    start = target(events, "ordinary_start", "d")["mono"]
    x["grant_to_native_ms"] = round((start - int(grant["ms"]) * MS) / MS, 2)
    x["native_to_first_ms"] = round((normal[0] - start) / MS, 2)
    x["grant_to_first_ms"] = round((normal[0] - int(grant["ms"]) * MS) / MS, 2)
    assert x["grant_to_native_ms"] >= 0 and x["native_to_first_ms"] > 0


def block(p, order, check):
    result = audited_group(p, order, check, extend, not check)
    ref = reference(0)
    hist = calibration(result / "calibrate", ref)
    build = (result / "build-run.log").read_text().splitlines()
    assert [x for x in build if x.startswith("START ")] == ["START calibrate"] + [
        "START " + x for x in order
    ]
    assert (
        build.count("BUILD_OK") == 1 and build.count("ASYNC_COMPLETE") == len(order) + 1
    )
    start = get(result / order[0] / "w0/provision.json")["start_ms"]
    arms = {}
    for arm in order:
        d = result / arm
        seq = [x.split() for x in (d / "sequence").read_text().splitlines()]
        assert [x[:3] for x in seq] == [
            ["WAVE", arm, f"w{i}"] for i in range(len(WAVES))
        ]
        assert len({x[-1] for x in seq}) == 1
        assert (d / "limits").read_text().strip() == "2 1 adaptive"
        control = (d / "controller.log").read_text()
        assert records(control, "online") == [dict(width=str(WIDTH), fixed="1")]
        (config,) = records(control, "config")
        assert config["budget"] == "2" and config["guard"] == "1"
        stream(control, expected=2 * len(WAVES))
        runs = []
        for i in range(len(WAVES)):
            folder = d / f"w{i}"
            assert (folder / "controller.log").read_text() in control
            x = wave(folder, arm, inputs(folder.name, start), hist, ref, audit=choices)
            observe_pair(folder, x, ref)
            if i:
                assert min(map(int, x["ids"].values())) > max(
                    map(int, runs[-1]["ids"].values())
                )
            runs.append(x)
            print(p.name, arm, x["name"], x["steps"], x["useful_sps"], flush=True)
        arms[arm] = runs
    return dict(order=list(order), calibration=hist, arms=arms)


def contrast(pairs):
    parts = {k: summarize([p[k] for p in pairs]) for k in ARMS}
    base, new = (parts[k] for k in ARMS)
    delta = {k: new["steps_by_job"][k] - base["steps_by_job"][k] for k in JOBS}

    def net12(arm):
        return sum(
            x["pair_12s"] for p in pairs for x in p[arm]["decisions"] if "pair_12s" in x
        )

    return dict(
        steps={k: x["steps"] for k, x in parts.items()},
        pair_12s={k: net12(k) for k in ARMS},
        horizons={
            str(t): {
                k: round(v["cumulative_steps"][t] * BATCH / (len(pairs) * t), 4)
                for k, v in parts.items()
            }
            for t in (20, 30, 32, 36, 38, 40, 45, 50)
        },
        mean_d_wait_s={
            k: round(mean(p[k]["normal"]["d"]["wait_s"] for p in pairs), 3)
            for k in ARMS
        },
        mean_a_finish_s={
            k: round(mean(p[k]["optional"]["finish_s"] for p in pairs), 3) for k in ARMS
        },
        mean_last_s={k: v["mean_last_update_s"] for k, v in parts.items()},
        samples_s={k: x["samples_s"] for k, x in parts.items()},
        delta_by_job=delta,
        net=sum(delta.values()),
        pct=round(100 * sum(delta.values()) / base["steps"], 4),
        changed=sum(
            x["winner"] != x["baseline"] for p in pairs for x in p["eta"]["decisions"]
        ),
    )


def report(root, check, order=ORDER):
    blocks = {}
    pairs = []
    first = None
    for key, names in order.items():
        p = root / key
        hashes = [
            s
            for s in (p / "kit.sha256").read_text().splitlines()
            if not s.endswith("  cluster/isolated.sh")
        ]
        stamp = (hashes, (p / "result/versions.txt").read_bytes())
        if first is None:
            first = stamp
        assert stamp == first
        assert "CPU_ONLY_STEP" in (p / "job.log").read_text()
        assert (
            (p / "accounting.txt")
            .read_text()
            .strip()
            .endswith("|cpu=12,mem=32G,node=1|0:0")
        )
        blocks[key] = b = block(p, names, check)
        matched = [{a: b["arms"][a][i] for a in ARMS} for i in range(len(WAVES))]
        b["contrast"] = contrast(matched)
        pairs += matched
    summary = {a: summarize([p[a] for p in pairs]) for a in ARMS}
    by_scene = {
        c["name"]: contrast([p for p in pairs if p["joint"]["name"] == c["name"]])
        for c in WAVES
    }
    estimates = [
        x for p in pairs for a in ARMS for x in p[a]["decisions"] if x.get("eta_ms")
    ]
    forecasts = {}
    for source in ["review", "history", "both"]:
        errors = [
            x["eta_ms"] - x["observed_ms"]
            for x in estimates
            if source in (x["source"], "both")
        ]
        if errors:
            forecasts[source] = dict(
                n=len(errors),
                mae_ms=round(mean(map(abs, errors)), 2),
                max_ms=max(map(abs, errors)),
                bias_ms=round(mean(errors), 2),
            )
    return dict(
        window_s=WINDOW,
        samples_per_step=BATCH,
        inputs=list(WAVES),
        main=contrast([p for p in pairs if p["joint"]["name"] != "review"]),
        extra=by_scene["review"],
        all=contrast(pairs),
        summary=summary,
        scenes=by_scene,
        forecasts=forecasts,
        retrospective=dict(
            real_time_flips=sum(
                x["forecast_pick"] != x["observed_time_pick"] for x in estimates
            ),
            waited=sum("refreshed_pick" in x for x in estimates),
            price_flips=sum(
                x["observed_time_pick"] != x["refreshed_pick"]
                for x in estimates
                if "refreshed_pick" in x
            ),
        ),
        blocks=blocks,
    )


def rows(data):
    target = io.StringIO()
    w = csv.writer(target, lineterminator="\n")
    w.writerow(
        [
            "run",
            "scene",
            "mode",
            "samples_s",
            *[k + "_steps" for k in JOBS],
            "compete_s",
            "eta_source",
            "eta_ms",
            "pass_ms",
            "gain",
            "work",
            "loss_move",
            "loss_ordinary",
            "baseline",
            "chosen",
            "forecast_pick",
            "observed_time_pick",
            "refreshed_pick",
            "refreshed_cp",
            "quoted_cp",
            "used_checkpoint",
            "late_replay_if_static",
            "actual_replay",
            "net_a_12s",
            "net_d_12s",
            "pair_12s",
            "a_at_choice",
            "others_finished_s",
            "pair_to_window",
            "d_grant_to_native_ms",
            "d_native_to_first_ms",
            "d_grant_to_first_ms",
            "a_finish_s",
            "d_wait_s",
            "c_gap_s",
            "last_update_s",
        ]
    )
    for key, b in data["blocks"].items():
        for arm in ARMS:
            for x in b["arms"][arm]:
                (contest,) = [r for r in x["decisions"] if r["move"] and r["ordinary"]]
                w.writerow(
                    [
                        key,
                        x["name"],
                        arm,
                        x["useful_sps"],
                        *[x["steps"][k] for k in JOBS],
                        *[
                            contest.get(k)
                            for k in (
                                "s",
                                "source",
                                "eta_ms",
                                "observed_ms",
                                "gain",
                                "work",
                                "move_loss",
                                "ordinary_loss",
                                "baseline",
                                "winner",
                                "forecast_pick",
                                "observed_time_pick",
                                "refreshed_pick",
                                "refreshed_cp",
                            )
                        ],
                        contest.get("quoted_cp"),
                        contest.get("used_checkpoint"),
                        contest.get("late_replay_if_static"),
                        x["optional"].get("replayed", 0),
                        contest["net_a_12s"],
                        contest["net_d_12s"],
                        contest["pair_12s"],
                        contest["a_at_choice"],
                        contest["others_finished_s"],
                        contest["pair_to_window"],
                        contest["grant_to_native_ms"],
                        contest["native_to_first_ms"],
                        contest["grant_to_first_ms"],
                        x["optional"]["finish_s"],
                        x["normal"]["d"]["wait_s"],
                        x["hard"]["c"]["gap_s"],
                        x["last_update_s"],
                    ]
                )
    return target.getvalue()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check-sources", action="store_true")
    args = parser.parse_args()
    data = report(args.root, args.check_sources)
    for extension, text in [
        ("csv", rows(data)),
        ("json", json.dumps(data, indent=2) + "\n"),
    ]:
        dst = ROOT / "results" / ("eta." + extension)
        if args.write:
            dst.write_text(text)
        else:
            assert dst.read_text() == text
    print("Verified", data["main"], data["all"], data["forecasts"])
