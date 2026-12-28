"""Replay Q2.3 without injecting decisions or reading future steps into CM.

The workload extension, checkpoint, spare, one-sided diagnosis and past moves
in the scenario sweep are ALL hypothetical. Original episodes are run first.
"""

import csv, io, json, logging, sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from tools import replay_cm as r
from ccld_sop.benefit import Rates, compare, estimate

ARCHIVE = r.OUTPUT / "CCLD-RDMA-Balance"
SCENARIO = "hypothetical-equivalent-placement"


def start(d, root, *, scenario=False):
    meta = r.read(d / "manifest.json")
    if scenario:
        meta["checkpoint"] = str(root / "simulation-ckpt")
    r.create_inbox(root, meta, r.read(d / "domain.json"))
    active = set()
    for f in (d / "events").glob("*.jsonl"):
        row = r.lines(f)[0]
        assert row["kind"] == "process_start"
        active.add(row["host"])
        r.append(root / "events" / f.name, row)
    assigned = sorted(active) + (["spare-X"] if scenario else [])
    site = r.Site(sorted(active), assigned, assigned if scenario else [])
    m = r.manager(root, site)
    m.log_monitor.train_samples = 96 * 4
    return m


def ingest(m, d, after, until):
    """This experiment has exactly 32 sender sequence numbers per training step."""
    root = m.ctx.sop_inbox.root
    for kind in ("steps", "worker", "transport", "collective"):
        for f in d.glob("steps/*.jsonl" if kind == "steps" else kind + "-*.jsonl"):
            with (root / f.relative_to(d)).open("ab") as dest, f.open("rb") as src:
                for line in src:
                    x = json.loads(line)
                    if x.get("event") in (
                        "inject",
                        "partial_write",
                        "flush_seen",
                        "branch",
                        "finish",
                        "close",
                    ):
                        continue
                    if kind == "steps":
                        step = x["iteration"]
                    elif kind == "worker":
                        step = x.get("step", 0)
                    elif kind == "transport":
                        step = (x["seq"] + 31) // 32
                    else:
                        step = x["seq"]
                    if after < step <= until:
                        dest.write(line)


def inspect(m):
    plan, _ = r.tick(m)
    status = r.read(m.ctx.sop_inbox.root / "cm-status.json")
    assert plan == status["decision"]
    return plan, status.get("benefit")


def record_checkpoint(m, step):
    root = m.ctx.sop_inbox.view.checkpoint
    folder = root / f"iter_{step:07d}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "fixture.pt").write_bytes(b"metadata fixture, no weights")
    m.event_bus.publish(
        r.Event(
            r.EventType.LOG_MONITOR,
            dict(
                **m.ctx.sop_inbox.binding,
                type="checkpoint_saved",
                iteration=step,
                path=str(root),
            ),
        )
    )


def offer(m, wait=0, pause=30, ratios=(0.98, 0.99, 1.0), **overrides):
    """Synthetic observations for the decision boundary. Never persisted as history."""
    p = m.ctx.sop_planner
    proposal = dict(
        **p.inbox.binding,
        job=m.job_name,
        update=p.updated,
        ready_in_s=wait,
        pause_s=pause,
        profile=SCENARIO,
        bottleneck_host=m.slurm_mgr.active[0],
        candidate="spare-X",
        history=[
            dict(
                kind="replacement",
                profile=SCENARIO,
                attempt=f"hypothetical-{i}",
                before_tps=10000,
                after_tps=10000 * fraction,
            )
            for i, fraction in enumerate(ratios)
        ],
    )
    proposal.update(overrides)
    r.put(p.root / "switch-offer.json", proposal)


def project(m, seconds, rate):
    units = round(seconds * rate / 512)
    m.log_monitor.train_samples = m.ctx.sop_inbox.view.steps.samples + units * 4


def actual_rate(d, first, last):
    # Independent check, only AFTER inference. Both endpoints and all TP/PP ranks.
    def elapsed(f):
        rows = {e["step"]: e["mono"] for e in r.lines(f) if e["event"] == "update"}
        return rows[last] - rows[first - 1]

    workers = sorted(d.glob("worker-*.jsonl"))
    assert len(workers) == 16
    return 512e9 * (last - first + 1) / max(map(elapsed, workers))


def grouped(rows):
    return {k: round(v, 3) if type(v) is float else v for k, v in rows.items()}


def archived(d):
    with TemporaryDirectory() as tmp:
        m = start(d, Path(tmp))
        ingest(m, d, -1, 73)
        plan, early = inspect(m)
        assert plan["action"] == "CONTINUE"
        ingest(m, d, 73, 89)
        last, observed = inspect(m)
        assert last["action"] == "CONTINUE" and m.slurm_mgr.probes == 0
        if last["transport"] == "no_repair_observed":
            assert early is None and observed is None
            return None
        assert early["window"] == [42, 73] and observed["window"] == [58, 89]
        rate = early["rates"]["current"]
        assert abs(rate - actual_rate(d, 42, 73)) < 1e-6
        realized = actual_rate(d, 74, 89)
        before = early["rates"]["before"]
        assert abs(before - actual_rate(d, 17, 40)) < 1e-6
        return grouped(
            dict(
                case=d.name,
                action=plan["action"],
                before_tps=before,
                predicted_at_73_tps=rate,
                held_out_74_89_tps=realized,
                stay_ape_pct=100 * abs(rate / realized - 1),
                prior_ape_pct=100 * abs(before / realized - 1),
                cm_58_89_tps=observed["rates"]["current"],
                training=last["training"],
            )
        )


def scenarios(d):
    with TemporaryDirectory() as tmp:
        m = start(d, Path(tmp), scenario=True)
        ingest(m, d, -1, 89)
        _, base = inspect(m)
        record_checkpoint(m, 89)
        rates = base["rates"]
        for seconds in (600, 1800):
            project(m, seconds, rates["current"])
            for label, wait, ratios in [
                ("no_history", 0, ()),
                ("ready", 0, (0.98, 0.99, 1.0)),
                ("delayed", 60, (0.98, 0.99, 1.0)),
                ("pre_speed_only", 0, (1.0,)),
            ]:
                offer(m, wait=wait, ratios=ratios)
                plan, b = inspect(m)
                assert plan["action"] in ("CONTINUE", "REPLACE")
                if plan["action"] == "REPLACE":
                    assert (
                        label in ("ready", "pre_speed_only") and plan["from_step"] == 89
                    )
                    assert plan["target"].count("spare-X") == 8
                yield grouped(
                    dict(
                        case=d.name,
                        scenario=label,
                        approx_remaining_s=seconds,
                        before_tps=rates["before"],
                        current_tps=rates["current"],
                        fast_tps=rates["fast_window"],
                        min_tps=b.get("required_tps"),
                        fraction_needed=b.get("required_recovery_fraction"),
                        typical_tps=(b.get("forecast") or {}).get("typical"),
                        net_s=b.get("saved_s"),
                        conservative_s=b.get("conservative_saved_s"),
                        cm_action=plan["action"],
                        reason=b["verdict"],
                    )
                )


def controls(by_case):
    # Only earlier no-fault observations with the same number of paths.
    # This checks a HEALTHY extrapolation, never a measured replacement.
    for prefix in ("base", "ready"):
        earlier = []
        for i in range(3):
            name = prefix + str(i)
            d = by_case[name]
            ref = actual_rate(d, 17, 40)
            pred = estimate(ref, earlier)
            truth = actual_rate(d, 42, 89)
            if pred:
                yield grouped(
                    dict(
                        case=name,
                        earlier_n=len(earlier),
                        before_tps=ref,
                        predicted_healthy_tps=pred.typical,
                        actual_healthy_tps=truth,
                        ape_pct=100 * abs(pred.typical / truth - 1),
                        pre_only_ape_pct=100 * abs(ref / truth - 1),
                    )
                )
            earlier.append((ref, truth))


def conditional_reference(by_case, whatif):
    # Absolute rates on the original healthy pair, never used as replacement labels.
    # The three four-path controls finished before the last four injected runs.
    speeds = [actual_rate(by_case["ready" + str(i)], 42, 89) for i in range(3)]
    for row in whatif:
        d = by_case[row["case"]]
        if row["scenario"] != "no_history" or d.parents[2].name != "last":
            continue
        current = actual_rate(d, 58, 89)
        tokens = round(row["approx_remaining_s"] * current / 512) * 512
        stay = tokens / current
        need = tokens / (stay - 30)
        assert abs(need - row["min_tps"]) < 0.001 and row["cm_action"] == "CONTINUE"
        yield grouped(
            dict(
                case=d.name,
                seconds_at_current_rate=stay,
                required_tps=need,
                healthy_low=min(speeds),
                healthy_median=median(speeds),
                healthy_high=max(speeds),
                if_low_saved_s=stay - 30 - tokens / min(speeds),
                if_median_saved_s=stay - 30 - tokens / median(speeds),
                if_high_saved_s=stay - 30 - tokens / max(speeds),
                cm_without_switch_history=row["cm_action"],
            )
        )


def historical(by_case):
    # Reproduce the old no-rollback sensitivity independently from raw records.
    with (ARCHIVE / "switch.csv").open() as stream:
        reference = list(csv.DictReader(stream))
    assert len(reference) == 36
    for row in reference:
        case = row["case"]
        d = by_case[case]
        before = round(actual_rate(d, 17, 40), 2)
        current = round(actual_rate(d, 42, 89), 2)
        assert before == float(row["pre_tok_s"]) and current == float(
            row["current_tok_s"]
        )
        ratio = float(row["assumed_rate_fraction"])
        forecast = estimate(before, [(1, ratio)])
        result = compare(
            Rates(before, current, current),
            1800 * current,
            60,
            30,
            0,
            forecast,
            fresh=True,
        )
        assert abs(result.saved_s - float(row["time_saved_s"])) < 0.00051


def emit(name, rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    target = r.ROOT / "results" / name
    if "--check" in sys.argv:
        assert buf.getvalue() == target.read_text(), target
    else:
        target.write_text(buf.getvalue())
    print(name, len(rows))


def main():
    if not __debug__:
        raise ValueError("assertions required")
    logging.disable(logging.WARNING)
    cases = {
        d.name: d
        for d in sorted((ARCHIVE / "evidence").glob("*/result/node-0/*"))
        if d.is_dir()
    }
    original = [x for d in cases.values() if (x := archived(d))]
    assert len(cases) == 18 and len(original) == 12
    whatif = [s for row in original for s in scenarios(cases[row["case"]])]
    assert len(whatif) == 96 and not any(
        x["cm_action"] == "REPLACE" and x["scenario"] == "no_history" for x in whatif
    )
    historical(cases)
    emit("benefit-holdout.csv", original)
    emit("healthy-control.csv", list(controls(cases)))
    refs = list(conditional_reference(cases, whatif))
    assert len(refs) == 8
    emit("healthy-reference.csv", refs)
    emit("benefit-scenarios.csv", whatif)
    print(
        "Holdout median errors (%)",
        *(median(x[k] for x in original) for k in ("stay_ape_pct", "prior_ape_pct")),
    )


if __name__ == "__main__":
    main()
