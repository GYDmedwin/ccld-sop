"""Optional one-host replacement for an actively training job."""

from dataclasses import asdict, replace
import json

from ccld_sop.benefit import Rates, compare, estimate, estimate_pause, Pause
from ccld_sop.elastic import ElasticPlan
from ccld_sop.policy import Action, Plan, decide


def measure(inbox, health):
    """Use the same two complete windows used by CM, regardless of its alarm label."""
    obs = inbox._transport_health
    steps = inbox.view.steps
    recent = health["windows"][-2:]
    start, end = recent[0]["first"], recent[-1]["last"]
    ref = health["reference"]
    seqs = {row["seq"] for row in obs.layouts.values()}
    (seq,) = seqs
    rows = obs.updates[0]
    # The first receipt in a restored generation has a cumulative sample
    # counter. Keep the absolute step throughout pricing and replay.
    first = (getattr(steps, "base", None) or 0) + 1
    counter = rows[first]["samples"]
    if type(counter) is not int or counter % first:
        raise ValueError("nonuniform progress")
    batch = counter // first
    if (
        type(seq) is not int
        or seq <= 0
        or type(batch) is not int
        or batch <= 0
        or inbox.skipped
        or steps.common != steps.updated
        or steps.samples != batch * steps.updated
        or any(
            rows[i]["samples"] != batch * i
            for i in range(ref["first"] - 1, steps.updated + 1)
        )
    ):
        raise ValueError("nonuniform progress")
    unit = seq * batch
    elapsed = max(
        obs.updates[r][end]["mono"] - obs.updates[r][start - 1]["mono"]
        for r in range(inbox.view.world)
    )
    rate = (end - start + 1) * unit * 1e9 / elapsed
    fast = max(rate, *(1000 * unit / w["step_ms"] for w in recent))
    return Rates(1000 * unit / ref["step_ms"], rate, fast), seq, unit, (start, end)


def completed(offer):
    """Use completed earlier attempts in the same workload and placement class."""
    profile = offer.get("profile")
    seen = {offer["attempt"]}
    for row in offer.get("history", []):
        if (
            not profile
            or row["profile"] != profile
            or row["kind"] != "replacement"
            or row["attempt"] in seen
        ):
            continue
        seen.add(row["attempt"])
        yield row


def history(offer):
    for row in completed(offer):
        yield row["before_tps"], row["after_tps"]


def initialization(start, layout):
    """Rank zero on the surviving machine. Never subtract different hosts' clocks."""
    if not start or not layout or start.get("pid") != layout.get("worker_pid"):
        return None
    if start.get("rank") != 0 or layout.get("rank") != 0:
        return None
    # Older archives record only the supervisor's wall clock.
    if "observed_mono_ns" in start:
        a, b = start["observed_mono_ns"], layout.get("mono")
    else:
        a, b = start.get("observed_ns"), layout.get("ns")
    if type(a) is int and type(b) is int and 0 < a < b:
        return (b - a) / 1e9
    return None


def handover(offer, init_s):
    # A legacy offer with an explicit fixed cost remains reproducible.
    if "pause_s" in offer:
        return Pause(offer["pause_s"], offer["pause_s"], 0, "provided")
    return estimate_pause(
        init_s,
        (
            (x["pause_s"], x.get("restart_init_s"))
            for x in completed(offer)
            if "pause_s" in x
        ),
    )


def consider(planner, facts, health, plan, now):
    """No forecast, no scope, or no authorized handover leaves the job running."""
    capacity = getattr(planner, "capacity", None)
    grow = getattr(capacity, "elastic_return", None)
    if plan.action != Action.CONTINUE or (
        grow is None
        and (
            health.get("transport") != "frames_repaired"
            or health.get("performance") != "observed"
        )
    ):
        return plan, None

    report = {}

    def keep(reason):
        return plan, dict(report, verdict=reason)

    try:
        if grow is None:
            rates, seq, unit, window = measure(planner.inbox, health)
        else:
            if not grow.warm(planner.view):
                return keep("waiting_for_window")
            rates, seq, unit, window, forecast = grow.measure(
                planner.inbox, capacity.durations
            )
            report["basis"] = "original_layout"
        report.update(rates=asdict(rates), window=list(window), tokens_per_update=unit)
        if rates.current >= rates.before:
            return keep("no_training_loss")
        total = getattr(planner.manager.log_monitor, "train_samples", None)
        consumed = planner.view.steps.samples
        if type(total) is not int or total <= 0:
            return keep("unknown_work")
        remaining = max(0, total - consumed) * seq
        report.update(remaining_tokens=remaining, stay_s=remaining / rates.current)
        if not remaining:
            return keep("finished")

        path = planner.root / "switch-offer.json"
        dual = getattr(getattr(planner, "capacity", None), "dual", False) is True
        # Only a fresh delivery from the bidding session can authorize a move.
        offer = (
            json.loads(path.read_text())
            if not grow and not dual and path.is_file()
            else {}
        )
        binding = dict(
            planner.inbox.binding,
            job=planner.manager.job_name,
            update=facts.common_update,
        )
        if getattr(planner, "capacity", None) and not (
            offer.get("candidate")
            and offer.get("ready_in_s") == 0
            and all(offer.get(k) == v for k, v in binding.items())
        ):
            offer = planner.capacity.ask(facts, report)
            if offer and "quote_id" in offer:
                report["quote_id"] = offer["quote_id"]
        if not offer:
            return keep("too_late" if "handover" in report else "no_offer")
        if any(
            type(offer[k]) is not type(value) or offer[k] != value
            for k, value in binding.items()
        ):
            return keep("stale_offer")

        wait = offer["ready_in_s"]
        init_s = (
            None
            if grow
            else initialization(
                planner.inbox.start, planner.inbox._transport_health.layouts[0]
            )
        )
        timing = handover(offer, init_s)
        if timing is None:
            return keep("no_handover_history")
        pause = timing.typical
        if grow is None:
            forecast = estimate(rates.before, history(offer))
        ckpt = planner.view.candidate()
        if ckpt is None or ckpt > facts.common_update:
            return keep("no_checkpoint_candidate")
        redo = (facts.common_update - ckpt) * unit
        result = compare(
            rates, remaining, wait, pause, redo, forecast, slow_pause_s=timing.slow
        )
        report.update(
            ready_in_s=wait,
            pause_s=pause,
            init_s=init_s,
            handover=asdict(timing),
            from_step=ckpt,
            redo_now_tokens=redo,
            forecast=asdict(forecast) if forecast else None,
            **asdict(result),
        )
        if result.required_tps is None:
            return keep("too_late")
        report["required_recovery_fraction"] = (result.required_tps - rates.current) / (
            rates.before - rates.current
        )
        if forecast is None:
            return keep("no_comparable_replacements")
        if dual:
            if result.conservative_saved_s is None:
                return keep("no_robust_gain")
            if result.saved_s is None or result.saved_s <= 0:
                return keep("no_typical_gain")
        elif not result.worthwhile:
            return keep("no_robust_gain")

        if "quote_id" in report and not dual:
            return keep("optional_gain")

        # Affected pairs alone cannot distinguish which endpoint to replace.
        source, target = offer.get("bottleneck_host"), offer.get("candidate")
        endpoints = (
            {grow.source}
            if grow
            else {facts.hosts[r] for pair in health["affected_dp"] for r in pair}
        )
        if source not in endpoints:
            return keep("unverified_bottleneck")
        if "quote_id" in report:
            return keep("optional_gain")
        if (
            not isinstance(target, str)
            or not target
            or target in facts.hosts
            or wait > 0
        ):
            return keep("await_capacity_while_training")

        inventory = planner.probe(
            facts.hosts, now, (source, target, facts.common_update)
        )
        # A hard loss discovered by NHC must use the original safety policy.
        mandatory = decide(replace(facts, checkpoint=ckpt), inventory)
        if mandatory.action != Action.CONTINUE:
            # Retain the hard evidence even if the optional offer disappears.
            planner.down.update(set(facts.hosts) & inventory.check_failed)
            planner.refresh = True
            planner.probe_key = "mandatory"
            return mandatory, dict(report, verdict="mandatory_recovery")
        if (
            target not in inventory.spares
            or not set((*facts.hosts, target)) <= inventory.ready
            or target in inventory.unavailable
        ):
            return keep("no_usable_grant")
        if grow:
            mapping, command, _ = grow.partition(planner, target, ckpt)
            return ElasticPlan(
                Action.REPLACE,
                "earlier_completion",
                mapping,
                "whole_job",
                ckpt,
                partition=command,
            ), dict(report, verdict="replace")
        mapping = tuple(target if h == source else h for h in facts.hosts)
        return Plan(
            Action.REPLACE, "earlier_completion", mapping, "whole_job", ckpt
        ), dict(report, verdict="replace")
    except (OSError, ValueError, KeyError, IndexError, TypeError, ArithmeticError):
        return keep("invalid_performance_input")
