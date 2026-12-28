"""Replay the pre-switch arm. Corrupt only runtime evidence, never a live job."""

import json
from tools import replay_cm as cm
from experiments.one_side.boundary import BoundaryHealth
import pytest


@pytest.mark.parametrize(
    "mutation", ["none", "no_delivery", "both_healthy", "both_down"]
)
def test_one_sided_handover_evidence(tmp_path, mutation):
    src = cm.OUTPUT / "CCLD-Switch/evidence/a4/result/node-0/stop1"
    active = cm.restore_rdma(src, tmp_path)
    for f in tmp_path.glob("transport-*.jsonl"):
        rows = cm.lines(f)
        with f.open("w") as out:
            for x in rows:
                if (
                    x["event"] == "delivered"
                    and x["rank"] == 8
                    and mutation == "no_delivery"
                ):
                    continue
                if x["event"] == "boundary_switch" and mutation in {
                    "both_healthy",
                    "both_down",
                }:
                    x["status"] = 3 if mutation == "both_healthy" else 6
                print(json.dumps(x), file=out)
    manager = cm.manager(tmp_path, cm.Site(active, active))
    manager.ctx.sop_inbox._transport_health = BoundaryHealth()
    plan, _ = cm.tick(manager)
    health = manager.ctx.sop_planner.last_health
    if mutation == "none":
        assert plan["action"] == "CONTINUE"
        assert health["common"] == 89
        assert {x["fault_rank"] for x in health["repairs"]} == {8, 12}
    else:
        assert plan["action"] == "WAIT"
        assert health["transport"] == "unconfirmed"


@pytest.mark.parametrize(
    "step_id,state,nodes,ok",
    [
        ("1.23", "RUNNING", "train[1-3]", True),
        ("1.99", "RUNNING", "train[1-3]", False),
        ("1.23", "COMPLETED", "train[1-3]", False),
        ("1.23", "RUNNING", "train[1-2]", False),
    ],
)
def test_real_step_only(monkeypatch, step_id, state, nodes, ok):
    from experiments.one_side import live

    hosts = ["train1", "train2", "train3"]
    pool = live.Step(hosts)

    def query(cmd, **kwargs):
        if cmd == ["scontrol", "-o", "show", "step", "1.23"]:
            return f"StepId={step_id} State={state} NodeList={nodes} Nodes=3\n"
        assert cmd == ["scontrol", "show", "hostnames", nodes]
        return "\n".join(hosts if nodes.endswith("3]") else hosts[:2])

    monkeypatch.setenv("SLURM_JOB_ID", "1")
    monkeypatch.setenv("SLURM_STEP_ID", "23")
    monkeypatch.setattr(live.subprocess, "check_output", query)
    valid, _ = pool.get_job_nodes()
    assert valid == ok


@pytest.mark.parametrize(
    "run,grant,action",
    [
        ("b1", True, "CONTINUE"),
        ("c1", False, "CONTINUE"),
        ("c1", True, "REPLACE"),
    ],
)
def test_same_snapshot_different_visibility(tmp_path, monkeypatch, run, grant, action):
    """Rescore the same pre-decision prefix under two observations of the grant."""
    from tools.replay_benefit import start, ingest, record_checkpoint
    from experiments.one_side import live

    src = cm.OUTPUT / "CCLD-Switch/evidence" / run / "result/node-0/auto1"
    offer = cm.read(src / "switch-offer.json")
    m = start(src, tmp_path, scenario=True)
    m.ctx.sop_inbox._transport_health = BoundaryHealth()
    m.log_monitor.train_samples = (89 + {"b1": 1536, "c1": 800}[run]) * 4
    ingest(m, src, -1, 89)
    for worker in tmp_path.glob("worker-*.jsonl"):
        worker.write_text(
            "".join(
                json.dumps(x) + "\n" for x in cm.lines(worker) if x["event"] != "branch"
            )
        )
    record_checkpoint(m, 89)
    cm.tick(m)
    hosts = offer["history"][0]["trio"]
    m.slurm_mgr = m.ctx.node_pool_proxy = live.Step(hosts)
    (tmp_path / "standby").write_text(hosts[2])
    cm.put(tmp_path / "switch-offer.json", offer)
    step = offer["attempt"].rsplit(".", 1)[0]
    job, idx = step.split(".")
    monkeypatch.setenv("SLURM_JOB_ID", job)
    monkeypatch.setenv("SLURM_STEP_ID", idx)
    monkeypatch.setenv("SHARED", str(tmp_path))

    def query(cmd, **kwargs):
        if cmd == ["scontrol", "-o", "show", "step", step]:
            return (
                f"StepId={step} State=RUNNING NodeList={','.join(hosts)}"
                if grant
                else ""
            )
        assert cmd == ["scontrol", "show", "hostnames", ",".join(hosts)]
        return "\n".join(hosts)

    monkeypatch.setattr(live.subprocess, "check_output", query)
    p, _ = cm.tick(m)
    assert p["action"] == action
    benefit = m.ctx.sop_planner.last_benefit
    original = cm.read(src / "sealed.json")["benefit"]
    assert (
        benefit["forecast"] == original["forecast"]
        and benefit["saved_s"] == original["saved_s"]
    )
    if run == "c1":
        assert benefit["verdict"] == ("replace" if grant else "no_usable_grant")
        assert benefit["conservative_saved_s"] > 0
    if action == "REPLACE":
        assert p["target"] == [hosts[0]] * 8 + [hosts[2]] * 8
