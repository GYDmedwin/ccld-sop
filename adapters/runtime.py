"""Runtime's upward-only interface. Usable with or without a job planner."""

import json
import time

from cluster_manager.event.event_bus import Event, EventType
from cluster_manager.runtime.balanced_health import BalancedInbox

from adapters.observation import Coverage
from adapters.hardware import HostProbe
from adapters.runtime_events import RuntimeEvents


DEVICE_KINDS = frozenset((
    "port_down", "port_error", "device_missing", "device_fatal", "gpu_ue", "memory_ue",
))


def _requirement_conflict(msg, view):
    """Accept a witnessed incompatibility, independent of attribution to a rank."""
    if (
        msg.get("provisional")
        or msg.get("observed_after_completion")
        or msg.get("category") == "coverage_gap"
    ):
        return False
    if msg.get("kind") == "requirement_conflict":
        # Producers compare requirements on the same input/configuration.
        # Keep the two opaque witness IDs local to the observer.
        tokens = (msg.get("expected"), msg.get("observed"))
        return (
            msg.get("verified") is True
            and all(isinstance(x, str) and x.strip() for x in tokens)
            and tokens[0].strip() != tokens[1].strip()
        )

    # The analyzer already partitions *local* ranks by signature. A tie can
    # prove disagreement even if the analyzer cannot identify a faulty rank.
    event = view.communication
    groups = msg.get("operation_signature_groups")
    if (
        not event
        or msg.get("category") not in ("collective_mismatch", "hang")
        or msg.get("kind") not in ("H2", "undetermined")
        or "blocked_by_op_count" in msg
        or msg.get("missing_ranks") or msg.get("unknown_ranks")
        or msg.get("rank_mapping_status") != "verified"
        or event.get("domain_source") == "conflict"
        or not isinstance(groups, list)
        or len(groups) < 2
    ):
        return False
    members = msg.get("comm_members")
    if (
        not isinstance(members, list)
        or not all(type(r) is int and 0 <= r < view.world for r in members)
        or len(set(members)) != len(members)
    ):
        return False
    ranks, signatures = [], set()
    width = None
    for group in groups:
        if not isinstance(group, dict):
            return False
        local, sig = group.get("ranks"), group.get("signature")
        if (
            not isinstance(local, list) or not local or not all(type(r) is int for r in local)
            or not isinstance(sig, list) or len(sig) not in (3, 4, 5, 6)
            or (width and width != len(sig))
            or type(sig[1]) is not int or sig[1] < 0
            or not all(isinstance(s, str) and s.strip() for s in sig[:1] + sig[2:])
        ):
            return False
        width = len(sig)
        ranks.extend(local)
        # op/count/type and optional reduction are API requirements.
        # Differences in the selected algorithm or protocol alone do not count.
        api = sig[:3] + (sig[-1:] if width in (4, 6) else [])
        signatures.add(tuple(s.strip().lower() if isinstance(s, str) else s for s in api))
    return len(signatures) > 1 and sorted(ranks) == list(range(len(members)))


class RuntimeInbox(BalancedInbox):
    def __init__(self, root, job_name, *, local_hardware=True):
        super().__init__(root, job_name)
        self.job = job_name
        self._read_nodes = False
        self.requirement_conflict = False
        self.coverage = Coverage()
        self.runtime_events = RuntimeEvents(
            self.root, self.view, HostProbe() if local_hardware else None, self.job
        )

    def take_anomalies(self):
        """Deliver changes once on this execution's existing inbox."""
        if self._read_nodes:
            self._read_nodes = False
            self._node_evidence()
        return self.runtime_events.take()

    def save(self):
        # The job manager owns its status file. This observer only exports changes.
        return self.view.status()

    def poll(self, bus):
        if self.closed or time.monotonic() < self.next_poll:
            return
        self.runtime_events.begin_batch()
        # Read watermarks first, then consume their underlying receipts.
        # Publish them last so registrations and steps are visible before
        # coverage is evaluated, even when a writer advances mid-poll.
        observations = []
        for path in (self.root / "observations").glob("*.jsonl"):
            try:
                for raw in self.lines(path):
                    row = json.loads(raw)
                    if (
                        not isinstance(row, dict)
                        or row.get("instance") != path.stem
                        or row.get("source") != "steps"
                        or row.get("kind") not in ("step_observation", "input_gap")
                    ):
                        raise ValueError("bad observation")
                    observations.append(Event(EventType.RECOVERY_EVIDENCE, row))
            except (OSError, ValueError):
                # Only this writer's negative evidence is no longer usable.
                for r, item in list(self.coverage.reports.items()):
                    if item["instance"] == path.stem:
                        del self.coverage.reports[r]
                observations = [e for e in observations if e.payload["instance"] != path.stem]
        super().poll(bus)
        for event in observations:
            bus.publish(event)
        self._read_nodes = True

    def _node_evidence(self):
        # Process registrations have now reached the runtime view. Raw driver
        # events and host counters never enter the job manager's event bus.
        for path in [*self.root.glob("rdma-*.jsonl"), *(self.root / "hardware").glob("*.jsonl")]:
            rdma = path.parent == self.root
            try:
                for line in self.lines(path):
                    try:
                        msg = json.loads(line)
                        if not isinstance(msg, dict):
                            raise ValueError("invalid observation source")
                        if (
                            f"rdma-{msg.get('rank')}" if rdma else msg.get("instance")
                        ) != path.stem:
                            continue
                        if rdma:
                            if msg.get("job", self.job) == self.job and all(
                                msg.get(k, v) == v for k, v in self.binding.items()
                            ):
                                self.runtime_events.rdma(msg)
                        elif msg.get("job") == self.job:
                            self.runtime_events.observe_hardware(msg)
                    except ValueError:
                        self.runtime_events.gaps.add("hardware_stream")
            except (OSError, ValueError):
                self.runtime_events.gaps.add("hardware_stream")

    def receive(self, event):
        if self.closed:
            return
        m = event.payload
        signals = self.runtime_events
        scoped = (
            m.get("job", self.job) == self.job
            and m.get("attempt") == self.view.attempt
            and type(m.get("epoch")) is int
            and m["epoch"] == self.view.epoch
        )
        if m.get("job", self.job) != self.job:
            return
        if (
            event.type == EventType.RECOVERY_EVIDENCE
            and m.get("source") == "steps"
            and m.get("kind") in ("step_observation", "input_gap")
        ):
            self.coverage.observe(self.view, m)
            if (
                m["kind"] == "input_gap"
                and type(m.get("rank")) is int
                and self.coverage.reports.get(m.get("rank")) is m
            ):
                self.runtime_events.training(
                    "input_gap", m.get("iteration"), m["rank"], m["observed_ns"]
                )
            return
        self.view.communication = None
        issue = self.view.steps and self.view.steps.issue
        summary = super().receive(event)
        if not scoped:
            return summary
        if event.type == EventType.RECOVERY_EVIDENCE:
            if (
                not self.requirement_conflict
                and (m.get("kind") == "requirement_conflict" or "operation_signature_groups" in m)
                and _requirement_conflict(m, self.view)
            ):
                self.requirement_conflict = True
                signals.training(
                    "requirement_conflict", stamp=m.get("observed_ns") or m.get("watch_time_ns")
                )
            if self.view.communication:
                signals.communication(self.view.communication, m.get("watch_time_ns"))
            elif m.get("kind") in ("process_start", "process_exit"):
                signals.process(m)
            elif m.get("kind") == "input_gap" or m.get("category") == "coverage_gap":
                signals.training("input_gap", stamp=m.get("observed_ns") or m.get("watch_time_ns"))
            elif (
                m.get("kind") == "step_end"
                and self.view.steps
                and self.view.steps.issue
                and not issue
            ):
                signals.training(self.view.steps.issue, m.get("iteration"))
        elif event.type == EventType.LOG_MONITOR:
            if m.get("type") in ("slow", "hang", "timeout", "loss", "inf", "exit"):
                # A log hint cannot stand in for a supervised process exit.
                signals.training(
                    "log_" + m["type"], m.get("cur_iter"), stamp=m.get("observed_ns")
                )
        return summary

    def poll_transport(self):
        health = super().poll_transport()
        self.runtime_events.repairs(health)
        return health
