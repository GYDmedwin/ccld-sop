"""Use the regular CM planner. Resource checks here cover the private step only."""

import json, os, time, socket
from pathlib import Path
from boundary import BoundaryHealth
from cluster_manager.runtime.sop import atomic_json


def decide_at_gate(root, health):
    import logging

    logging.disable(logging.INFO)
    from live import Step, manager, tick, EventType, Event

    hosts = os.environ["TRIO"].split(",")
    assert socket.gethostname().split(".")[0] == hosts[0]
    # Three-node Slurm step, preflight checks on all hosts and live idle check on spare.
    grant = Path(os.environ["SHARED"]) / "standby"
    assert grant.read_text().strip() == hosts[2]
    site = Step(hosts)
    m = manager(root, site)
    m.ctx.sop_inbox._transport_health = BoundaryHealth.from_command(m.ctx.sop_planner)
    ckpt = m.ctx.sop_inbox.view.checkpoint
    assert len(list((ckpt / "iter_0000089").glob("*.pt"))) == 8
    m.event_bus.publish(
        Event(
            EventType.LOG_MONITOR,
            dict(
                **m.ctx.sop_inbox.binding,
                type="checkpoint_saved",
                iteration=89,
                path=str(ckpt),
            ),
        )
    )
    plan, cmd = tick(m)
    h = m.ctx.sop_planner.last_health
    assert (
        h["common"] == 89 and h["performance"] == "observed" and len(h["repairs"]) == 4
    )
    sources = {
        m.ctx.sop_inbox.view.instances[x["fault_rank"]]["host"] for x in h["repairs"]
    }
    assert len(sources) == 1
    source = sources.pop()
    cfg = json.loads(Path("prior.json").read_text())
    (rail,) = {x["primary"] for x in h["repairs"]}
    profile = f"rail{rail}"
    samples = [x for x in cfg if x["profile"] == profile and x["trio"] == hosts]
    offer = dict(
        **m.ctx.sop_inbox.binding,
        job=m.job_name,
        update=89,
        ready_in_s=0,
        profile=profile,
        bottleneck_host=source,
        candidate=hosts[2],
        history=samples,
    )
    atomic_json(root / "switch-offer.json", offer)
    plan, cmd = tick(m)
    report = m.ctx.sop_planner.last_benefit
    assert report.get("rates") and plan["action"] in {"REPLACE", "CONTINUE"}, (
        report,
        plan,
    )
    if plan["action"] == "REPLACE":
        assert plan["target"] == [hosts[0]] * 8 + [hosts[2]] * 8
    # Keep a timestamped projection for error analysis even when S alone rules out a swap.
    forecast = report.get("forecast")
    projected = None
    if forecast and forecast["typical"] > 0:
        here = report["stay_s"]
        there = report["pause_s"] + report["remaining_tokens"] / forecast["typical"]
        projected = dict(
            continue_s=here,
            move_s=there,
            saved_s=here - there,
            rate=forecast["typical"],
        )
    proof = dict(
        projected=projected,
        observation=m.ctx.sop_planner.last_coverage,
        checked=site.checked,
        slurm_step=site.record,
        monotonic_ns=time.monotonic_ns(),
        wall_ns=time.time_ns(),
        health=h,
        plan=plan,
        benefit=report,
        offer=offer,
        source=source,
        probes=site.probes,
    )
    atomic_json(root / "sealed.json", proof)
    print("SEALED", plan["action"], report, flush=True)
    return plan
