"""Audit one autonomous, manager-executed hybrid run without a forced control.

All event ordering across files uses the retained node's monotonic clock.
The spare is authorized by a private controller within the outer allocation.
"""

import argparse
import json
from math import isclose
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ccld_sop.opportunity import Work
from experiments.hybrid_grant import audit, paired, score
from experiments.one_side.verify import devices, lines, load, one, proof, rate


def _choice(chain, sealed):
    exp = one(chain, "experiment")
    assert exp["arm"] in ("auto", "managed"), "experimental control"
    assert not any(x["event"] == "veto" for x in chain)
    remaining = exp["remaining"]
    assert type(remaining) is int and 128 <= remaining <= 800
    assert exp["policy_budget"] == remaining
    choice = one(chain, "cm_choice")
    plan = sealed["plan"]
    assert plan["mode"] == "managed", "no managed publication"
    assert plan["action"] in ("REPLACE", "CONTINUE")
    assert choice["plan"] == plan and choice["benefit"] == sealed["benefit"]
    assert sealed["benefit"]["remaining_tokens"] == 512 * remaining
    return exp, plan


def _call(rpc, op):
    (entry,) = [x for x in rpc if x["op"] == op]
    return entry


def _timeline(old, chain, capacity, moved, source):
    """Seconds since the live evidence arrived on the retained host."""
    events = {
        "observation": one(chain, "ccld")["mono"],
        "ask": one(capacity, "ask")["mono"],
        "quote": one(capacity, "quote")["mono"],
    }
    if moved:
        events.update(
            request=one(capacity, "move")["mono"],
            delivery=one(chain, "delivered")["mono"],
            target_probe=one(chain, "checked_grant")["mono"],
            approval=one(capacity, "approved")["mono"],
            activate=one(capacity, "activate")["mono"],
        )
    events["branch"] = one(lines(old / "worker-0.jsonl"), "branch")["mono"]
    if moved:
        (launch,) = [e for e in chain if e["event"] == "start" and e["epoch"] == 1]
        (ready,) = [e for e in chain if e["event"] == "ready" and e["node"] == source]
        events.update(
            old_exited=one(chain, "fenced")["mono"],
            new_launch=launch["mono"],
            common_update=one(chain, "common")["mono"],
            verified=one(capacity, "verified")["mono"],
            released=one(chain, "released")["mono"],
            readmitted=ready["mono"],
        )
    last = old.parent / "resume1" if moved else old
    events["training_complete"] = one(lines(last / "worker-0.jsonl"), "complete")[
        "mono"
    ]
    return {k: (v - events["observation"]) / 1e9 for k, v in events.items()}


def _handoff(old, sealed, chain, capacity, rpc, report):
    """Bind the one-shot executor claim to its authorization and both replies."""
    plan = sealed["plan"]
    req = report["request"]
    (claim,) = old.glob("handover-*.json")
    assert claim.name == f"handover-{req}.json"
    keys = "job attempt epoch request action reason scope original target from_step"
    assert load(claim) == {k: plan[k] for k in keys.split()}
    assert one(chain, "delivered")["receipt"] == sealed["grant"]
    assert one(capacity, "move_delivery")["receipt"] == sealed["grant"]
    move = one(capacity, "move")
    assert move["request"]["request_id"] == req
    assert Work(**move["work"]) == Work.from_estimate(89, sealed["benefit"])
    approval = one(capacity, "approved")
    assert approval["request"] == req and approval["benefit"] == sealed["benefit"]
    activation = one(capacity, "activate")
    assert activation["plan"] == dict(
        job=report["coordination"]["private_job"],
        attempt=report["attempt"],
        request=req,
        epoch=1,
        hosts=plan["target"],
        checkpoint=89,
    )
    ack, release = _call(rpc, "acknowledge"), _call(rpc, "release")
    verified, returned = one(capacity, "verified"), one(capacity, "release")
    assert verified["reply"] == ack["result"]
    assert (
        returned["node"] == sealed["source"] and returned["kept"] == release["result"]
    )
    (check,) = [
        x for x in chain if x["event"] == "inspection" and x["node"] == sealed["source"]
    ]
    assert (
        one(chain, "common")["mono"]
        < one(capacity, "resumed")["mono"]
        < ack["start"]
        < ack["end"]
        < one(chain, "acknowledged")["mono"]
        < verified["mono"]
        < release["start"]
        < release["end"]
        < one(chain, "released")["mono"]
        < returned["mono"]
        < check["mono"]
    )
    assert one(chain, "completed")["request"] == req
    assert not any(e["event"] == "continued" for e in chain)
    return activation["plan"]


def _continue(folder, sealed, chain, capacity, rpc, hosts, total, arm):
    old = folder / "result/node-0/auto1"
    plan = sealed["plan"]
    assert plan["original"] == plan["target"] and not plan.get("request")
    assert sealed["grant"] is None and not list(old.glob("handover-*.json"))
    assert [x["event"] for x in capacity] == ["ask", "quote", "estimate"]
    assert not any(
        x["event"] in ("fenced", "delivered", "common", "acknowledged", "released")
        for x in chain
    )
    assert one(chain, "start")["placement"] == list(hosts[:2])
    assert one(chain, "continued")["plan"] == plan
    ready = one(chain, "ready")
    assert ready["node"] == hosts[2] and ready["mono"] < one(chain, "start")["mono"]
    audit.check_idle(ready["reading"])
    assert not any(
        x["op"] in ("readback", "reconcile", "acknowledge", "release") for x in rpc
    )
    if arm == "auto" and any(e["event"] == "comparison_request" for e in chain):
        # Some auto runs probe the scheduler *after* opening the keep-training
        # gate. Never count this probe as a manager-issued allocation request.
        score.verify_stay(folder, total - 89)
        assert score.native(old.parent, chain, sealed)["meta_mode"] == "diagnostic"
    else:
        assert not any(x["op"] in ("move", "status", "cancel") for x in rpc)
        assert not any(x["event"].startswith("comparison_") for x in chain)
    final = load(old.parent / "slurm/final.json")
    assert final == _call(rpc, "close")["result"]
    assert final["job"][1] == ["v0001", "v0002"]
    spare = final["nodes"]["v0003"]
    assert spare["State"] == "IDLE" and spare["Comment"] == "SOP2/READY/0"
    workers, communication, _ = paired._stay(folder, total)
    paired._relay(old, workers)
    durations = paired._durations(workers, workers, total)
    assert one(workers[0], "complete")["mono"] < one(chain, "continued")["mono"]
    return dict(
        attempt=plan["attempt"],
        hosts=hosts[:2],
        final=total,
        layout=dict(DP=2, TP=4, PP=2),
        communication=communication,
        ranks_per_generation=16,
        retained_samples=4 * total,
        healthy_tps=rate(workers, 16, 40),
        rerouted_tps=rate(workers, 57, 89),
        continued_tps=rate(workers, 105, total),
        branch_to_completion_s=durations["branch"],
        remaining_tps_with_handover=512 * (total - 89) / durations["branch"],
        activation=None,
        unused_spare=hosts[2],
    )


def verify(directory):
    if not __debug__:
        raise RuntimeError("Enable Python assertions for evidence checks")
    folder = Path(directory)
    root = folder / "result/node-0"
    old = root / "auto1"
    chain = lines(root / "chain.jsonl")
    sealed = load(old / "sealed.json")
    exp, plan = _choice(chain, sealed)
    total = 89 + exp["remaining"]
    moved = plan["action"] == "REPLACE"
    assert (folder / "result/selected").read_text().strip() == (
        "stop" if moved else "stay"
    )
    manifest = load(old / "manifest.json")
    assert plan["attempt"] == manifest["attempt"] and plan["epoch"] == 0
    assert plan["job"] == manifest["job"] == "mixed"
    assert not (old / "hold.json").exists()
    status = load(old / "cm-status.json")
    assert plan == status["decision"] == load(old / "cm-plan.json")
    assert (
        status["step_evidence"]["common_update"] == status["checkpoint_candidate"] == 89
    )
    assert status["benefit"] == sealed["benefit"]
    health = load(old / "observed.json")
    assert status["transport_health"] == sealed["health"] == health
    assert plan["transport"] == health["transport"] == "frames_repaired"
    assert plan["training"] == health["training"] == "degraded"
    incoming = one(chain, "ccld")
    observation = incoming["report"]
    assert observation["step"] == health["common"] == 89
    assert observation["communication"] == health["communication"]
    assert observation["connections"] == [x["connection"] for x in health["repairs"]]
    assessment = one(chain, "assess")
    assert (
        assessment["coverage"]["valid"]
        and assessment["affected"] == health["affected_dp"]
    )
    init = load(root / "slurm/initial.json")
    initial = one(chain, "initial")
    assert initial["private"] == {k: init[k] for k in ("run", "job", "hosts", "spare")}
    (spare,) = [h for h, v in initial["map"].items() if v == init["spare"]]
    hosts = (*devices(old), spare)
    assert assessment["source"] == sealed["source"] == hosts[1]
    assert plan["original"] == [hosts[0]] * 8 + [hosts[1]] * 8
    _, builds = paired._outer(folder, plan["attempt"], hosts)
    experiment = paired._experiment(folder, chain, hosts, total)
    capacity = lines(old / "capacity.jsonl")
    rpc = lines(root / "slurm/rpc.jsonl")
    assert all("error" not in x and x["run"] == init["run"] for x in rpc)
    assert _call(rpc, "bind")["result"] == [init["job"], plan["attempt"], 0]
    quote = _call(rpc, "quote")
    ask, reply = one(capacity, "ask"), one(capacity, "quote")
    estimate = one(capacity, "estimate")
    assert (
        ask["request"]
        == reply["request"]
        == dict(
            job_id=init["job"],
            attempt=plan["attempt"],
            epoch=0,
            request_id=estimate["quote_id"],
            update=89,
            minimum=0,
            target=1,
            retained=list(hosts[:2]),
        )
    )
    assert estimate["verdict"] == (
        "optional_gain" if moved else sealed["benefit"]["verdict"]
    )
    assert all(estimate[k] == v for k, v in sealed["benefit"].items() if k != "verdict")
    assert quote["args"] == [quote["result"]["request"]]
    assert dict(ask["request"], retained=init["hosts"]) == quote["args"][0]
    assert reply["candidate"] == spare and quote["result"]["candidate"] == init["spare"]
    choice = one(chain, "cm_choice")
    assert (
        incoming["mono"]
        < assessment["mono"]
        < ask["mono"]
        < quote["start"]
        < quote["end"]
        < reply["mono"]
        < estimate["mono"]
        < choice["mono"]
        < one(lines(old / "worker-0.jsonl"), "branch")["mono"]
    )
    forecast = score.forecast(sealed["benefit"], sealed["profile"]["history"])
    assert forecast["cm_wants_move"] == moved
    if moved:
        report = audit.audit(folder, total=total)
        assert report["restored"][1] == spare
        paired._relay(old, proof(old, True))
        paired._relay(root / "resume1", proof(root / "resume1", False), resumed=True)
        report["coordination"] = audit.verify_control(folder, report)
        report["activation"] = _handoff(old, sealed, chain, capacity, rpc, report)
        report["review"] = audit.verify_review(folder, report, required=True)
    else:
        report = _continue(
            folder, sealed, chain, capacity, rpc, hosts, total, exp["arm"]
        )
    report["outer"] = audit.verify_outer(
        folder, report, unused_spare=report.get("unused_spare")
    )
    rates = sealed["benefit"]["rates"]
    assert isclose(report["healthy_tps"], rates["before"], abs_tol=0.01)
    assert isclose(report["rerouted_tps"], rates["current"], abs_tol=0.01)
    (lib,) = [value for key, value in builds.items() if "librccl.so" in key]
    assert all(
        one(lines(old / f"worker-{i}.jsonl"), "layout")["lib"] == lib for i in range(16)
    )
    report.update(
        experiment=experiment,
        mode=plan["mode"],
        action=plan["action"],
        quote_id=reply["request"]["request_id"],
        forecast=forecast,
        seconds_from_observation=_timeline(
            old, chain, capacity, moved, sealed["source"]
        ),
        remaining=exp["remaining"],
        loaded_rccl_sha256=lib,
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(verify(parser.parse_args().directory), indent=2, allow_nan=False))
