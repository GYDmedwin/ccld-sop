"""Local control-plane checks. No cluster, device, or training processes."""

import json
import subprocess
from unittest.mock import Mock

import pytest

from tools.controller_fixture import compile_controller
from tools.replay_cm import (
    Site,
    tick,
    EventType,
    create_inbox,
    manager,
    append,
    read,
    OUTPUT,
)
from tests.test_cm import task, update, write, feed, checkpoint
from adapters.metastack.health import inspect_referral, refer
from adapters.coordination import Coordination
from adapters.sharing import Sharing
from adapters.metastack import MetaStack


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    return compile_controller(tmp_path_factory.mktemp("ops"), "../tests/operations")


class Nodes:
    """Only Slurm I/O is stubbed. Use the controller's actual RPC handlers."""

    def __init__(self, proc):
        self.proc = proc

    def send(self, text):
        self.proc.stdin.write(text + "\n")
        self.proc.stdin.flush()
        code, comment, busy = self.proc.stdout.readline().strip().split()
        if int(code):
            raise ValueError("rejected")
        return dict(
            NodeName="v0002",
            Comment=comment,
            State="ALLOCATED" if int(busy) else "IDLE",
            GresUsed="gpu:8" if int(busy) else "gpu:0",
        )

    def run(self, *args):
        if "show" in args:
            return self.send("read")
        return self.send(args[-1].removeprefix("Comment="))

    fields = staticmethod(dict)


def test_native_inspection(native):
    with subprocess.Popen(
        [native, "review"], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as child:
        try:
            site = Nodes(child)
            ch = Mock(job="1", s=site)
            ch.verify.return_value = dict(NodeList="v[0001-0002]")
            name, nonce = "v0002", "c" * 16
            for invalid in (f"{nonce}:v0003:v[0001-0002]", f"{nonce}:v0002:v0001"):
                with pytest.raises(ValueError, match="rejected"):
                    site.send("SOP3:REVIEW:" + invalid)
            owned = ["v0001", name]
            for _ in range(2):
                assert refer(ch, name, owned, nonce) == "CHECKING"
            probe = Site([], [])
            assert inspect_referral(site, probe, name) == "busy" and probe.probes == 0
            first = site.send("read")["Comment"].split("/")[2]
            with pytest.raises(ValueError):
                site.send(f"SOP2:RESULT:{first}:PASS")
            site.send("release")
            assert inspect_referral(site, probe, name) == "unknown"
            probe.failed.add(name)
            assert inspect_referral(site, probe, name) == "QUARANTINED"
            site.send("SOP2:CHECK")
            with pytest.raises(ValueError):
                site.send(f"SOP2:RESULT:{first}:PASS")
            probe.failed.clear()
            probe.passed.add(name)
            assert inspect_referral(site, probe, name) == "NORMAL"
            assert inspect_referral(site, probe, name) is None
        finally:
            child.stdin.close()
        assert child.wait(timeout=5) == 0


@pytest.mark.parametrize("cause", ["exit", "loss", "failed", "invalid"])
def test_health_scope(task, cause):
    update(task, 1)
    checkpoint(task)
    write(task, 1, "process_exit", code=3)
    site = task.slurm_mgr
    if cause == "loss":
        site.assigned.remove("b")
    elif cause in ("failed", "invalid"):
        site.passed.remove("b")
        if cause == "failed":
            site.failed.add("b")
    p = task.ctx.sop_planner
    cap = p.capacity = Mock(approval=None, need=None, hold=None)
    cap.evaluate.return_value = None
    cap.port.refer.return_value = "CHECKING"
    plan, _ = tick(task)
    report = json.loads((p.root / "cm-status.json").read_text())["node_review"]
    if cause == "failed":
        assert plan["action"] == "REPLACE"
        before = report["referrals"]["b"]
        assert before["status"] == "CHECKING"
        cap.port.refer.assert_called_once_with(
            "b", frozenset(("a", "b", "c")), before["ticket"]
        )
        site.failed.remove("b")
        site.passed.add("b")
        p.refresh = True
        assert tick(task)[0]["action"] == "REPLACE"
        assert "b" not in p.resources.ready and not p.resources.check_failed
        assert cap.port.refer.call_count == 1
        cap.port.disposition.return_value = "NORMAL"
        p.next_review = 0
        tick(task)
        assert tick(task)[0]["action"] == "RESTART_SAME"
    else:
        assert (
            plan["action"]
            == {"exit": "RESTART_SAME", "loss": "REPLACE", "invalid": "WAIT"}[cause]
        )
        assert report["outside_allocation"] == (["b"] if cause == "loss" else [])
        assert not report["check_failed"]
        cap.port.refer.assert_not_called()
    assert not site.banned


def workers(root, hosts, epoch, checkpoint_dir, *, case=None):
    """Archived parallel groups with synthetic identity/step receipts, no trainer."""
    layout = read(OUTPUT / "CCLD-Switch/evidence/c2/result/node-0/auto1/domain.json")
    b = dict(attempt="run", epoch=epoch)
    meta = dict(job="train", **b, step_receipts=True, checkpoint=str(checkpoint_dir))
    if epoch:
        meta["resume_step"] = 1
    create_inbox(root, meta, layout)
    site = Site(list(dict.fromkeys(hosts)), list(dict.fromkeys(hosts)), set(hosts))
    m = manager(root, site)
    for i, host in enumerate(hosts):
        name = f"p{epoch}_{i}"
        rec = dict(**b, instance=name, host=host, rank=i, pid=epoch * 1000 + 100 + i)
        device = 6 if case == "device" and i == 7 else i % 8
        append(
            root / "events" / (name + ".jsonl"),
            dict(rec, kind="process_start", device=str(device)),
        )
        if case == "absent" and i == 11:
            continue
        append(
            root / "steps" / (name + ".jsonl"),
            dict(
                rec,
                kind="step_end",
                iteration=1 + epoch,
                consumed_samples=(1 + epoch) * 128,
                skipped=case == "skipped",
            ),
        )
    if epoch:
        feed(
            m,
            EventType.LOG_MONITOR,
            type="checkpoint_loaded",
            iteration=1,
            path=str(checkpoint_dir),
        )
    else:
        checkpoint(m)
    tick(m)
    return m


def prepared(tmp_path, case=None, local=False, optional=False):
    old = workers(tmp_path, ["a"] * 8 + ["b"] * 8, 0, tmp_path / "ckpt")
    p = old.ctx.sop_planner
    port = Mock(requires_executor=True)
    port.acknowledge.return_value = "VERIFIED"
    port.reconcile.return_value = {"JobState": "RUNNING"}
    session = (
        Sharing(p, port, "7", budget_ms=500, profile={})
        if optional
        else Coordination(p, port, "7", budget_ms=500)
    )
    ids = [v["instance"] for v in p.view.instances.values()]

    def launch(action):
        root = tmp_path / "new"
        root.mkdir()
        new = workers(
            root, action["hosts"], action["epoch"], tmp_path / "ckpt", case=case
        )
        digests = {i: "shard" + str(i % 8) for i in range(16)}
        if case == "shard":
            digests[10] = "wrong"
        return (
            "old" if case == "token" else action["request"],
            new.ctx.sop_inbox,
            digests,
        )

    if case != "unbound":
        session.bind_checkpoint(
            Mock(return_value=ids[:-1] if case == "writer" else ids),
            Mock(side_effect=launch),
        )
    if not optional:
        append(
            tmp_path / "events/p0_15.jsonl",
            dict(
                **p.inbox.binding,
                kind="process_exit",
                instance="p0_15",
                rank=15,
                pid=115,
                host="b",
                code=3,
            ),
        )
        if not local:
            old.slurm_mgr.assigned.remove("b")
        tick(old)
    return old, session


def deliver(old, session):
    assert session.need.retained == ("a",) and session.need.minimum == 1

    def readback():
        old.slurm_mgr.assigned.append("c")
        old.slurm_mgr.passed.add("c")
        return dict(
            status="DELIVERED",
            request=session.need.request_id,
            new_host="c",
            allocation=["a", "c"],
        )

    session.port.readback.side_effect = readback
    tick(old)
    return tick(old)[0]


@pytest.mark.parametrize(
    "case",
    [
        "local",
        "replacement",
        "writer",
        "token",
        "skipped",
        "absent",
        "shard",
        "device",
        "unbound",
    ],
)
def test_rank_layout(tmp_path, case):
    m, s = prepared(tmp_path, case, local=case == "local")
    try:
        if case == "unbound":
            assert s.planner.previous["reason"] == "missing_checkpoint_executor"
            s.port.submit.assert_not_called()
            return
        if case == "local":
            plan = s.planner.previous
            proof = s.execute_checkpoint(plan)
            assert proof["first"] == 2
            s.port.submit.assert_not_called()
            s.port.acknowledge.assert_not_called()
            return
        plan = deliver(m, s)
        assert (
            plan["target"] == ["a"] * 8 + ["c"] * 8
            and plan["request"] == s.need.request_id
        )
        if case == "replacement":
            proof = s.execute_checkpoint(plan)
            assert proof["first"] == 2 and proof["digests_checked"]
            s.port.acknowledge.assert_called_once()
            with pytest.raises(ValueError):
                s.execute_checkpoint(plan)
            s.checkpoints.launch.assert_called_once()
        else:
            with pytest.raises(ValueError):
                s.execute_checkpoint(plan)
            if case == "writer":
                s.checkpoints.launch.assert_not_called()
            s.port.acknowledge.assert_not_called()
            assert s.hold["owner"] == "operator"
    finally:
        s.close()


@pytest.mark.parametrize(
    "stage", ["pending", "delivered", "unclear", "lost_reply", "claimed"]
)
def test_stale_minimum(tmp_path, stage):
    m, s = prepared(tmp_path)
    try:
        if stage == "lost_reply":
            s.port.readback.side_effect = TimeoutError
        else:
            if stage != "pending":
                deliver(m, s)
            if stage == "unclear":
                s.port.withdraw_need.side_effect = TimeoutError
            if stage == "claimed":
                (tmp_path / f"handover-{s.need.request_id}.json").touch()
            (tmp_path / "ckpt/iter_0000001/rank.pt").unlink()
        plan, _ = tick(m)
        assert plan["action"] == "WAIT"
        if stage in ("lost_reply", "claimed"):
            assert s.hold["reason"] == (
                "handoff_unknown" if stage == "lost_reply" else "invalidated_request"
            )
            s.port.withdraw_need.assert_not_called()
        else:
            s.port.withdraw_need.assert_called_once_with(s.need, s.delivery)
            assert s.hold["reason"] == "invalidated_request"
            assert (s.hold["status"] == "WITHDRAWN") == (stage != "unclear")
        if stage == "pending":
            s.port.readback.assert_not_called()
        assert s.hold["owner"] == "operator"
        s.checkpoints.retire.assert_not_called()
        s.port.acknowledge.assert_not_called()
        fresh = Coordination(s.planner, s.port, "7", budget_ms=500)
        assert fresh.hold == s.hold
        fresh.close()
    finally:
        s.close()


def test_posted_minimum_native(native):
    subprocess.run([native, "abort"], check=True)


@pytest.mark.parametrize("stage", ["QUEUED", "OFFER", "DELIVERED", "UNKNOWN"])
def test_undo_at_port(stage):
    from ccld_sop.capacity import Request

    req = Request("7", "run", 1, "a" * 16, 1, 1, 1, ("v0001",))
    s = Mock()
    s.fields = dict
    ch = Mock(sent=None, s=s)
    ch.verify.return_value = dict(
        NodeList="v0001", JobId="7", JobState="RUNNING", StartTime="t", Restarts="0"
    )
    mgr = Mock(current_job_id=7)
    mgr.recovery_channel.return_value = ch
    port = MetaStack(mgr, req.retained, "run", 1)
    port.submit(req, 500)
    changes = []

    def native(*args):
        if args[0] == "squeue":
            return (
                ("NO_CAPACITY" if "cancel" in changes else stage)
                + ":"
                + req.request_id
                + ":v0002"
            )
        if args[2] == "show":
            return dict(Comment="SOP2/IN_USE/7")
        if args[-1].startswith("NodeList="):
            changes.append("return")
        if args[-1].startswith("Comment=SOP3:CANCEL:"):
            changes.append("cancel")

    s.run.side_effect = native
    if stage == "UNKNOWN":
        with pytest.raises(ValueError):
            port.withdraw_need(req, None)
        assert not changes
        return
    receipt = None
    if stage == "DELIVERED":
        receipt = dict(
            status=stage,
            request=req.request_id,
            new_host="v0002",
            allocation=["v0001", "v0002"],
        )
        with pytest.raises(ValueError):
            port.withdraw_need(req, None)
        assert not changes
    port.withdraw_need(req, receipt)
    assert changes == (["return", "cancel"] if receipt else ["cancel"])
    assert not ch.sent


def test_startup_attention(task):
    p = task.ctx.sop_planner
    p.progress_at -= 1000000
    assert tick(task)[0]["action"] == "WAIT"
    status = lambda: read(p.root / "cm-status.json")
    assert status()["follow_up"]["reason"] == "first_update_unconfirmed"
    update(task, 1)
    assert tick(task)[0]["action"] == "CONTINUE"
    assert "follow_up" not in status()
    feed(task, EventType.LOG_MONITOR, type="inf")
    assert tick(task)[0]["reason"] == "training_inf"
    assert status()["follow_up"]["owner"] == "operator"


def test_expected_but_silent(task):
    root = task.ctx.sop_planner.root
    config = root / "manifest.json"
    config.write_text(json.dumps(dict(read(config), transport_ranks=[0, 1])))
    m = manager(root, task.slurm_mgr)
    update(m, 1)
    assert tick(m)[0]["action"] == "WAIT"
    status = read(root / "cm-status.json")
    assert status["transport_health"]["missing"] == [0, 1]
    assert status["follow_up"]["reason"] == "observation_gap"
    checkpoint(m)
    write(m, 1, "process_exit", code=1)
    assert tick(m)[0]["action"] == "RESTART_SAME"


def test_rate_review_without_repair(task):
    root = task.ctx.sop_planner.root
    config = root / "manifest.json"
    config.write_text(json.dumps(dict(read(config), reference_step_ms=100)))
    m = manager(root, task.slurm_mgr)
    w = m.ctx.sop_inbox.review.window
    for i in range(1, 4 * w + 2):
        update(m, i)
        feed(
            m,
            EventType.LOG_MONITOR,
            type="iter",
            cur_iter=i,
            iter_time_ms=130 if i <= 2 * w + 1 else 100,
            consumed_samples=i * 4,
            skipped_iterations=0,
        )
        if i in (2 * w + 1, 4 * w + 1):
            assert tick(m)[0]["action"] == "CONTINUE"
            doc = read(root / "cm-status.json")
            assert doc["training_review"]["state"] == (
                "degraded" if i == 2 * w + 1 else "stable"
            )
            assert ("follow_up" in doc) == (i == 2 * w + 1)
            assert not m.ctx.sop_planner.reports.path.exists()
    assert m.slurm_mgr.probes == 0


@pytest.mark.parametrize("mode", ["renew", "named", "hard"])
def test_second_incident_and_scope(native, mode):
    subprocess.run([native, mode], check=True)


def test_checkpoint_on_dedicated_spare(tmp_path):
    from adapters.standby import Owner, StandbyCoordination

    m, s = prepared(tmp_path, optional=True)
    p = s.planner
    port = s.port
    port.scope = ("7", "run", 0)
    port.spare = "c"
    port.register.return_value = dict(version="f" * 16)
    pool = m.slurm_mgr
    pool.assigned.append("c")
    pool.passed.add("c")
    owner = Owner(
        port,
        pool,
        dict(attempt="run", size=2, epoch=0, engine="fixed_layout"),
        False,
        Mock(),
    )
    port.register.assert_called_once_with(pool.active, 1, False)

    def local(req, node):
        assert node == "c" and req.retained == ("a",)
        return dict(
            status="DELIVERED",
            allocation=["a", "c"],
            local=True,
            new_host=node,
            request=req.request_id,
        )

    port.use_local.side_effect = local
    session = StandbyCoordination(p, owner, budget_ms=500)
    session.bind_checkpoint(s.checkpoints.retire, s.checkpoints.launch)
    s.close()
    try:
        append(
            tmp_path / "events/p0_15.jsonl",
            dict(
                **p.inbox.binding,
                kind="process_exit",
                instance="p0_15",
                rank=15,
                pid=115,
                host="b",
                code=3,
            ),
        )
        pool.assigned.remove("b")
        plan, _ = tick(m)
        assert plan["target"] == ["a"] * 8 + ["c"] * 8
        assert session.execute_checkpoint(plan)["first"] == 2
        port.submit.assert_not_called()
        port.acknowledge.assert_called_once()
        assert owner.frozen
    finally:
        session.close()


def test_optional_move_of_eight_ranks(tmp_path):
    from ccld_sop.policy import Action, Evidence, Plan
    from tests.test_sharing import positive

    m, s = prepared(tmp_path, optional=True)
    s.profile["bottleneck_host"] = "b"
    prior = tuple(["a"] * 8 + ["b"] * 8)
    dest = tuple(["a"] * 8 + ["c"] * 8)
    gain = dict(positive(), window=[1, 1], from_step=1, redo_now_tokens=0)
    facts = Evidence(prior, 1)
    keep = Plan(Action.CONTINUE, "progress_confirmed", prior, "live")
    try:
        s.evaluate(facts, keep, gain)
        assert s.move.retained == ("a", "b")
        s.port.status.return_value = "OFFER"
        s.poll()
        s.port.readback.return_value = dict(
            request=s.move.request_id,
            status="DELIVERED",
            new_host="c",
            allocation=["a", "b", "c"],
        )
        s.evaluate(facts, keep, gain)
        s.port.release.return_value = ["a", "c"]
        chosen = Plan(Action.REPLACE, "earlier_completion", dest, "whole_job", 1)
        s.evaluate(facts, chosen, dict(gain, verdict="replace"))
        s.handover(s.approval)
        s.port.acknowledge.assert_called_once()
        s.port.release.assert_called_once_with(s.move, "b", ["a", "c"])
    finally:
        s.close()


def test_renew_after_confirmation():
    from adapters.metastack.standby import Standby

    slurm = Mock(current_job_id="1")
    port = Standby(slurm, ["v0001", "v0003"], "run", 1)
    ch = port.channel
    ch.initial = ["v0001", "v0003"]
    ch.sent = None
    ch.verify.return_value = {"NodeList": "v[0001,0003]"}
    port._write = Mock()
    port._reply = Mock(return_value=("REGISTERED", "0"))
    ticket = "d" * 16
    info = port.register(ch.initial, 1, False, previous=ticket)
    assert (
        port._write.call_args.args[0]
        == f"SOP3:RENEW:{ticket}:{info['version']}:1:0:none:v[0001,0003]"
    )
    port._reply.return_value = ("PENDING", "2")
    ch.sent = "e" * 16
    with pytest.raises(ValueError):
        port.protection()
    port.verified = ch.sent
    assert port.protection() == dict(
        version=info["version"], status="PENDING", actual="2", node=None
    )


def test_cannot_return_grant_after_claim(tmp_path):
    from tests.test_sharing import offer, keep, healthy
    from types import SimpleNamespace

    p = SimpleNamespace(
        root=tmp_path,
        updated=74,
        inbox=SimpleNamespace(binding={"epoch": 0, "attempt": "run"}),
        manager=SimpleNamespace(job_name="A"),
    )
    s = Sharing(p, Mock(), "1", profile={"bottleneck_host": "v0002"}, budget_ms=30000)
    try:
        req = offer(s)
        (tmp_path / f"handover-{req.request_id}.json").touch()
        with pytest.raises(ValueError, match="already claimed"):
            s.evaluate(healthy, keep, None)
        s.port.release.assert_not_called()
        s.port.cancel.assert_not_called()
    finally:
        s.close()


def test_slot_capacity(tmp_path):
    _, s = prepared(tmp_path, optional=True)
    try:
        s.port.devices_per_host = 8
        s.planner.view.instances[7]["device"] = "8"
        with pytest.raises(ValueError, match="outside host allocation"):
            s.bind_checkpoint(Mock(), Mock())
    finally:
        s.close()


@pytest.mark.parametrize(
    "kind", ["port_error", "device_fatal", "wc_error", "port_active"]
)
def test_runtime_refers_device_without_disabling_its_host(task, tmp_path, kind):
    from tests.test_runtime import rdma_event

    update(task, 1)
    p = task.ctx.sop_planner
    cap = p.capacity = Mock(approval=None, need=None, hold=None)
    cap.port.device_reviews = True
    cap.evaluate.return_value = None
    cap.port.refer.return_value = "CHECKING"
    cap.port.disposition.return_value = "CHECKING"
    tick(task)
    event = rdma_event(event=kind)
    for _ in range(2):
        append(tmp_path / "rdma-1.jsonl", event)
        assert tick(task)[0]["action"] == "CONTINUE"
    if kind in ("wc_error", "port_active"):
        assert not p.reviews and not cap.port.refer.called
        return
    entry = p.reviews["b"]
    cap.port.refer.assert_called_once_with(
        "b",
        frozenset(("a", "b", "c")),
        entry["ticket"],
        dict(kind=kind, device="shca_0:1", observed_ns=event["observed_ns"]),
    )
    p.refresh = True
    assert "b" in p.probe(("a", "b"), 0, "test").ready
    # An independent whole-host failure still takes precedence.
    task.slurm_mgr.passed.remove("b")
    task.slurm_mgr.failed.add("b")
    p.refresh = True
    assert "b" in p.probe(("a", "b"), 1, "test").unavailable
    assert not entry.get("component") and cap.port.refer.call_count == 1
