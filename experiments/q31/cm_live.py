"""Both jobs use DistributedJobManager, its EventBus, Planner and SlurmMgr."""

from pathlib import Path
from threading import RLock
from types import SimpleNamespace
import json, os, time

import expand
import inventory
from cluster_manager.controller.distributed_job_manager import DistributedJobManager
from cluster_manager.event.event_bus import EventType, Event
from cluster_manager.runtime.job_state_machine import JobStateMachine, JobCommand
from cluster_manager.runtime.run_state_manager import RunState
from cluster_manager.runtime.sop import atomic_json
from adapters.cm import DecisionInbox, Planner
from adapters.coordination import Coordination
from adapters.metastack import MetaStack
from tcp_health import TCPHealth

root = Path(os.environ["DEST"])
deadline = time.monotonic() + 100


def read(name, timeout=None):
    path = root / name
    until = deadline if timeout is None else min(deadline, time.monotonic() + timeout)
    while not path.exists():
        if time.monotonic() > until:
            raise TimeoutError(name)
        time.sleep(0.015)
    return json.loads(path.read_text())


class Inventory:
    """Pilot health means real virtual allocation and all eight simulated GRES."""

    def __init__(self, client, active):
        self.client = client
        self.active = active
        self.pool_lock = RLock()
        self.bl_mgr = self.detector = self

    def normal_nodes(self):
        ok, self.owned = self.client.get_job_nodes(verbose=False)
        if not ok:
            raise RuntimeError("allocation unknown")
        return self.owned

    def reconcile(self, target):
        """Refresh the job-local view from Slurm after the final native resize."""
        with self.pool_lock:
            owned = self.normal_nodes()
            if sorted(target) != sorted(owned):
                raise ValueError("CM active ranks differ from Slurm")
            self.active = list(target)
            atomic_json(
                root / "inventory.json",
                dict(active=self.active, owned=owned, spare=self.backup_nodes()),
            )

    def abnormal_nodes(self):
        return []

    def backup_nodes(self):
        return [n for n in self.owned if n not in self.active]

    def allocate_nodes(self, hosts, required_count):
        return SimpleNamespace(healthy_nodes=hosts, rejected_nodes=[])

    def add_current_snapshot_param(self, **kw):
        pass

    def run_nhc(self, path):
        hosts = Path(path).read_text().splitlines()
        for n in hosts:
            x = inventory.state(n)
            if x["State"] != "ALLOCATED" or x["GresUsed"].split("(")[0] != "gpu:8":
                return [], [], False
            if (
                n not in self.active
                and x.get("Comment") != "SOP2/IN_USE/" + self.client.current_job_id
            ):
                return [], [], False
        return hosts, [], True


def bind_manager(m, init, pool=None):
    # The existing runtime uses the numeric job ID as its training identity.
    # SlurmMgr retains the independently checked scheduler name.
    m.job_name = init["job"]
    m.log_monitor = SimpleNamespace(train_samples=init.get("updates", 0) * 2)
    m.ctx = SimpleNamespace(
        job_name=m.job_name,
        run_state=RunState.RUNNING,
        node_pool_proxy=(
            pool if pool is not None else Inventory(m.slurm_mgr, init["hosts"])
        ),
        local_notify=None,
        sop_inbox=DecisionInbox(root, m.job_name),
    )
    m.ctx.sop_planner = Planner(m)
    m.state_machine = JobStateMachine(m.ctx)


def bind_dp(init):
    b = read("state.json")
    assert all(b[k] == v for k, v in init.items())
    atomic_json(root / "domain.json", read("domain-0.json"))
    for rank, h in enumerate(b["hosts"]):
        pid = b["pids"][str(rank)]
        meta = dict(
            job=b["job"],
            attempt=b["attempt"],
            epoch=0,
            rank=rank,
            pid=pid,
            host=h,
            instance=f'{b["attempt"]}/{rank}/{pid}',
            kind="process_start",
        )
        atomic_json(root / f"events/{rank}.jsonl", meta)
    return b


def main():
    expand.isolate()
    init = read("allocation.json")
    m = DistributedJobManager(
        dict(
            job_name="train-" + root.name,
            job_id=init["job"],
            hostfile=str(root / "hosts"),
            cluster_schedule="SLURM",
        ),
        str(root),
    )
    port = MetaStack(m.slurm_mgr, init["hosts"], init["attempt"], 0)
    atomic_json(root / "manager.json", dict(job=init["job"]))
    tcp = init.get("engine") == "tcp"
    b = None if tcp else bind_dp(init)
    bind_manager(m, init)
    p = m.ctx.sop_planner
    if tcp:
        m.ctx.sop_inbox._transport_health = TCPHealth()
    session = Coordination(
        p, port, init["job"], budget_ms=30000, profile=init.get("profile")
    )
    drive(m, init, session, b)


def drive(m, init, session, b):
    p = m.ctx.sop_planner
    tcp = b is None
    try:
        if not tcp:
            session.enable_execution(
                read_dp=lambda name: read(
                    name, init.get("handoff_s") if name == "first_commit.json" else None
                )
            )
        saved = exited = False
        while time.monotonic() < deadline:
            if tcp and not saved and (root / "saved.json").exists():
                checkpoint = dict(
                    p.inbox.binding,
                    type="checkpoint_saved",
                    iteration=read("saved.json"),
                    path=str(root / "checkpoints"),
                )
                m.event_bus.publish(Event(EventType.LOG_MONITOR, checkpoint))
                saved = True
            if not tcp and not exited and (root / "process_exit.json").exists():
                x = read("process_exit.json")
                pid = x["pid"]
                rank = x["rank"]
                assert pid == b["pids"][str(rank)]
                atomic_json(
                    root / "events/exit.jsonl",
                    dict(x, instance=f'{b["attempt"]}/{rank}/{pid}'),
                )
                p.refresh = True
                exited = True
            cmd = m._next_command()
            if cmd not in (JobCommand.NONE, JobCommand.PUBLISH_PLAN):
                raise RuntimeError(str(cmd))
            m._execute(cmd)
            plan = p.previous
            if tcp:
                if p.updated == init["updates"]:
                    session.record("complete", action=plan["action"])
                    return
            elif session.proof:
                m.ctx.node_pool_proxy.reconcile(plan["target"])
                return
            elif session.hold:
                return
        raise TimeoutError("CM progress")
    finally:
        session.close()


if __name__ == "__main__":
    main()
