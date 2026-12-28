"""Connect the CM controller to one existing Slurm step. No submission path."""

from pathlib import Path
from threading import RLock
from types import SimpleNamespace
import os, subprocess

from cluster_manager.controller.distributed_job_manager import DistributedJobManager
from cluster_manager.runtime.job_state_machine import JobStateMachine, JobCommand
from cluster_manager.runtime.run_state_manager import RunState
from cluster_manager.event.event_bus import Event, EventBus, EventType
from adapters.cm import DecisionInbox, Planner


class Step:
    """The only spare inside this isolated 3-node step is its idle third host."""

    def __init__(self, hosts):
        self.nodes = hosts
        self.pool_lock = RLock()
        self.bl_mgr = self.detector = self
        self.probes = 0
        self.checked = []
        self.record = {}

    def normal_nodes(self):
        return list(self.nodes)

    def abnormal_nodes(self):
        return []

    def backup_nodes(self):
        return self.nodes[2:]

    def allocate_nodes(self, hosts, required_count):
        return SimpleNamespace(healthy_nodes=self.nodes, rejected_nodes=[])

    def add_current_snapshot_param(self, **facts):
        self.snapshot = facts

    def get_job_nodes(self, verbose=False):
        # Re-read the specific live step, not the parent job's whole allocation.
        step = os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"]
        # On this site squeue -s can omit an active ordinary step even when
        # the controller and accounting both list it. Query that exact step.
        info = subprocess.check_output(
            ["scontrol", "-o", "show", "step", step], text=True, timeout=7
        )
        fields = [
            dict(x.split("=", 1) for x in line.split() if "=" in x)
            for line in info.splitlines()
            if "StepId=" in line
        ]
        if len(fields) != 1:
            return False, []
        self.record = {
            k: fields[0].get(k) for k in ("StepId", "State", "NodeList", "TRES")
        }
        nodelist = self.record["NodeList"]
        if (
            self.record["StepId"] != step
            or self.record["State"] != "RUNNING"
            or not nodelist
        ):
            return False, []
        current = subprocess.check_output(
            ["scontrol", "show", "hostnames", nodelist], text=True, timeout=7
        ).splitlines()
        self.checked = current
        return current == self.nodes, current

    def run_nhc(self, path):
        # Input from the three step-local guards. No site-wide NHC while peers train.
        self.probes += 1
        requested = Path(path).read_text().splitlines()
        standby = Path(os.environ["SHARED"], "standby").read_text().strip()
        ok = set(requested) == set(self.checked) and standby == self.nodes[2]
        return (requested, [], True) if ok else ([], [], False)


def manager(root, site):
    m = object.__new__(DistributedJobManager)
    m.job_name = "mixed"
    m.event_bus = EventBus()
    m.ctx = SimpleNamespace(
        job_name=m.job_name,
        run_state=RunState.RUNNING,
        node_pool_proxy=site,
        local_notify=None,
        sop_inbox=DecisionInbox(root, m.job_name),
    )
    m.slurm_mgr = site
    m.log_monitor = SimpleNamespace(train_samples=(89 + int(os.environ["WORK"])) * 4)
    m.ctx.sop_planner = Planner(m)
    m.state_machine = JobStateMachine(m.ctx)
    return m


def tick(m):
    m.ctx.sop_inbox.next_poll = 0
    cmd = m._next_command()
    assert cmd in (JobCommand.PUBLISH_PLAN, JobCommand.NONE)
    assert m._execute(cmd) == JobCommand.NONE
    return m.ctx.sop_planner.previous, cmd
