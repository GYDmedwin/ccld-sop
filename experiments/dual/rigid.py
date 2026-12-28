"""Rigid workload in a private Slurm FrontEnd. Training receipts are simulated.

The workload injects a worker exit and an independent failed host check. The
CM chooses the plan, requests capacity and confirms a new common step before ACK.
"""

import json
from pathlib import Path
import re
from threading import RLock
import time
from types import SimpleNamespace

import expand
import inventory
from cluster_manager.controller.distributed_job_manager import DistributedJobManager
from cluster_manager.event.event_bus import Event, EventBus, EventType
from cluster_manager.node_management.slurm_manager import SlurmMgr
from cluster_manager.runtime.job_state_machine import JobCommand, JobStateMachine
from cluster_manager.runtime.run_state_manager import RunState
from cluster_manager.runtime.sop import atomic_json
from adapters.cm import DecisionInbox, Planner
from adapters.coordination import Coordination
from adapters.metastack import MetaStack
from adapters.metastack.health import inspect_referral


class Pool:
    """Native allocations, eight virtual GRES per node, no local standby."""

    def __init__(self, client, active):
        self.client, self.active = client, active
        self.pool_lock = RLock()
        self.bl_mgr = self.detector = self

    def normal_nodes(self):
        ok, self.owned = self.client.get_job_nodes(verbose=False)
        if not ok:
            raise RuntimeError("allocation unknown")
        return self.owned

    def backup_nodes(self):
        return [h for h in self.owned if h not in self.active]

    def abnormal_nodes(self):
        return []

    def allocate_nodes(self, hosts, required_count):
        return SimpleNamespace(healthy_nodes=hosts, rejected_nodes=[])

    def add_current_snapshot_param(self, **facts):
        pass

    def run_nhc(self, path):
        hosts = Path(path).read_text().splitlines()
        for h in hosts:
            state = inventory.state(h)
            if (
                state["State"] != "ALLOCATED"
                or state["GresUsed"].split("(")[0] != "gpu:8"
            ):
                return [], [], False
            if (
                h not in self.active
                and state.get("Comment") != "SOP2/IN_USE/" + self.client.current_job_id
            ):
                return [], [], False
        return hosts, [], True


def _tick(m):
    m.ctx.sop_inbox.next_poll = 0
    cmd = m._next_command()
    if (
        cmd not in (JobCommand.PUBLISH_PLAN, JobCommand.NONE)
        or m._execute(cmd) != JobCommand.NONE
    ):
        raise RuntimeError(f"unexpected command {cmd}")
    return m.ctx.sop_planner.previous


def _workers(root, pool, hosts, epoch, checkpoint):
    """Same simulated 16-rank layout on both sides of the handoff."""
    job = pool.client.current_job_id
    binding = dict(attempt="rigid-" + job, epoch=epoch)
    manifest = dict(job=job, **binding, step_receipts=True, checkpoint=str(checkpoint))
    if epoch:
        manifest["resume_step"] = 1
    groups = [dict(axis="DP", ranks=[i, i + 8]) for i in range(8)]
    groups += [dict(axis="TP", ranks=list(range(i, i + 4))) for i in range(0, 16, 4)]
    groups += [dict(axis="PP", ranks=[i, i + 4]) for i in range(16) if i % 8 < 4]
    (root / "events").mkdir(parents=True)
    (root / "steps").mkdir()
    atomic_json(root / "manifest.json", manifest)
    atomic_json(root / "domain.json", dict(world_size=16, groups=groups))
    for rank, host in enumerate(hosts):
        ident = f"p{epoch}_{rank}"
        row = dict(
            **binding,
            host=host,
            instance=ident,
            rank=rank,
            pid=100 + 1000 * epoch + rank,
        )
        atomic_json(
            root / "events" / (ident + ".jsonl"),
            dict(row, kind="process_start", device=str(rank % 8)),
        )
        atomic_json(
            root / "steps" / (ident + ".jsonl"),
            dict(
                row,
                kind="step_end",
                iteration=1 + epoch,
                consumed_samples=128 * (1 + epoch),
                skipped=False,
            ),
        )
    m = object.__new__(DistributedJobManager)
    m.job_name, m.slurm_mgr, m.event_bus = job, pool.client, EventBus()
    m.log_monitor = SimpleNamespace(train_samples=128 * (1 + epoch))
    m.ctx = SimpleNamespace(
        job_name=job,
        run_state=RunState.RUNNING,
        node_pool_proxy=pool,
        local_notify=None,
        sop_inbox=DecisionInbox(root, job),
    )
    m.ctx.sop_planner = Planner(m)
    m.state_machine = JobStateMachine(m.ctx)
    kind = "checkpoint_loaded" if epoch else "checkpoint_saved"
    m.event_bus.publish(
        Event(
            EventType.LOG_MONITOR,
            dict(**binding, type=kind, iteration=1, path=str(checkpoint)),
        )
    )
    if _tick(m)["action"] != "CONTINUE":
        raise RuntimeError("unconfirmed common step")
    return m


def _inspect(host):
    # Site-side inspection. A successful owner referral restores NORMAL, not READY.
    def probe(path):
        if Path(path).read_text().splitlines() == [host] and inventory.inspect(host):
            return [host], [], True
        return [], [], False

    until = time.monotonic() + 10
    while time.monotonic() < until:
        result = inspect_referral(expand, SimpleNamespace(run_nhc=probe), host)
        if result == "NORMAL":
            return result
        if result != "busy":
            raise RuntimeError(f"unconfirmed inspection {result}")
        time.sleep(0.05)
    raise TimeoutError("released host still busy")


def run(job, hosts, name, root):
    """Block until ACK. All timestamps use the controller host's monotonic clock."""
    expand.isolate()
    root = Path(root).resolve()
    job, hosts = str(job), list(hosts)
    if (
        not job.isdecimal()
        or not re.fullmatch(r"[\w.-]+", name)
        or len(set(hosts)) != 2
        or len(hosts) != 2
        or not all(re.fullmatch(r"v[0-9]{4}", h) for h in hosts)
    ):
        raise ValueError("expected one private two-node job")
    checkpoint = root / "checkpoint"
    data = checkpoint / "iter_0000001" / "rank.pt"
    data.parent.mkdir(parents=True)
    data.write_bytes(b"simulated checkpoint")
    client = SlurmMgr(name, "", str(root / "hosts"), job)
    pool = Pool(client, hosts)
    m = _workers(root, pool, [h for h in hosts for _ in range(8)], 0, checkpoint)
    p = m.ctx.sop_planner
    port = MetaStack(client, hosts, p.view.attempt, 0)
    session = Coordination(p, port, job, budget_ms=120000)

    def retire(action):
        return [v["instance"] for v in p.view.instances.values()]

    def launch(action):
        new = _workers(
            root / "resume", pool, action["hosts"], action["epoch"], checkpoint
        )
        return action["request"], new.ctx.sop_inbox, None

    try:
        session.bind_checkpoint(retire, launch)
        session.enable_execution()
        failed = hosts[-1]
        fault_ns = time.monotonic_ns()
        exited = dict(p.view.instances[15], **p.inbox.binding, rank=15)
        atomic_json(
            root / "events/exit.jsonl", dict(exited, kind="process_exit", code=3)
        )
        m.event_bus.publish(
            Event(
                EventType.NHC_MONITOR,
                dict(**p.inbox.binding, type="fault", abnormal_nodes=[failed]),
            )
        )
        plan = _tick(m)
        if (
            plan["reason"] != "reconcile_allocation"
            or p.reviews[failed]["status"] != "CHECKING"
        ):
            raise RuntimeError(f"missing owner referral {plan}")
        # The site removes the failed node before CM can request a replacement.
        port.channel.verify(hosts)
        expand.run("scontrol", "update", "JobId=" + job, "NodeList=" + hosts[0])
        port.channel.verify(hosts[:1])
        session.record("released", host=failed, review=p.reviews[failed])
        p.refresh = True
        plan = _tick(m)
        if not session.need or session.need.minimum != 1:
            raise RuntimeError(f"no mandatory request {plan}")
        until = time.monotonic() + 135
        while time.monotonic() < until:
            plan = _tick(m)
            if session.hold:
                raise RuntimeError(session.hold)
            if session.proof:
                break
        else:
            raise TimeoutError("mandatory request")
        proof = session.proof
        allocation = sorted(set(proof["hosts"]))
        native = port.reconcile(session.need, allocation)
        review = _inspect(failed)
        session.record("reinspected", host=failed, status=review)
        events = {
            row["event"]: row
            for row in map(json.loads, session.log.read_text().splitlines())
        }
        submit = events["submit"]["mono"]
        delivery = events["readback"]["mono"]
        result = dict(
            job=job,
            fault_ns=fault_ns,
            submit_ns=submit,
            delivery_ns=delivery,
            resumed_ns=events["resumed"]["mono"],
            verified_ns=events["verified"]["mono"],
            wait_s=(delivery - submit) / 1e9,
            request=session.need.request_id,
            new_host=session.delivery["new_host"],
            allocation=allocation,
            native=native,
            review=review,
            failed=failed,
            proof=proof,
            ack=events["verified"]["reply"],
        )
        atomic_json(root / "result.json", result)
        return result
    finally:
        session.close()
