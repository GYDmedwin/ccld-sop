"""Checkpoint restart. The scheduler owns hosts, the job owns partitions."""

from copy import deepcopy
from dataclasses import dataclass
import json
import os

from ccld_sop.elastic import select


def distinct(hosts):
    return tuple(dict.fromkeys(hosts))


def claim(root, key, approval):
    """Exclusive until a supervisor reconciles an interrupted operation."""
    if (root / "hold.json").exists():
        raise ValueError("handover on hold")
    try:
        with (root / f"handover-{key}.json").open("x") as f:
            json.dump(approval, f)
            f.flush()
            os.fsync(f.fileno())
    except FileExistsError as exc:
        raise ValueError("handover already claimed") from exc


@dataclass(frozen=True)
class Layout:
    hosts: tuple
    devices: tuple
    instances: tuple
    groups: frozenset

    @classmethod
    def read(cls, view):
        rows = [view.instances.get(i) for i in range(view.world)]
        if not rows or not all(rows):
            raise ValueError("missing worker registration")
        hosts = tuple(x["host"] for x in rows)
        ids = tuple(x["instance"] for x in rows)
        devices = tuple(str(x.get("device")) for x in rows)
        groups = frozenset((a, tuple(g)) for a, g in view.groups)
        if (
            not all(hosts)
            or not all(ids)
            or len(set(ids)) != len(rows)
            or not all(d.isdecimal() and d == str(int(d)) for d in devices)
            or len(set(zip(hosts, devices))) != len(rows)
        ):
            raise ValueError("invalid host or device layout")
        # Only declared, replicated DP shards. Full TP and PP membership
        # must be preserved but tensor contents can differ across shards.
        dp = [r for a, g in groups if a == "DP" for r in g]
        if sorted(dp) != list(range(view.world)):
            raise ValueError("missing or overlapping DP groups")
        return cls(hosts, devices, ids, groups)

    def check_target(self, target):
        # A host may move, but may not split, merge, or reorder local devices.
        if len(target) != len(self.hosts) or not all(target):
            raise ValueError("missing rank")
        host_map = dict(zip(self.hosts, target))
        if len(set(host_map.values())) != len(host_map) or tuple(
            host_map[h] for h in self.hosts
        ) != tuple(target):
            raise ValueError("not a whole-host substitution")


@dataclass(frozen=True)
class FencedGroup:
    """Optional effective cursor from the same barrier that fenced the writers."""

    instances: tuple
    step: int
    samples: int
    batch: int


class LocalRetryStopped(Exception):
    """All replacement writers have already exited on the original allocation."""


class CheckpointRestart:
    """Site callbacks must stop all old writers and return fresh supervised evidence.

    retire(activation) returns the joined/fenced instance IDs, including prior
    exits, or a FencedGroup for fixed-work training. launch(activation) returns (request_id, new DecisionInbox, optional
    rank->digest map). Copy action["restart"], when present, into the new
    manifest before starting the workers. Neither callback may allocate or release nodes.
    elastic(binding, directory, step) is an optional read-only Snapshot
    provider. A changed layout requires a restored-state digest per rank.
    """

    def __init__(self, planner, retire, launch, *, elastic=None):
        self.planner = planner
        self.layout = Layout.read(planner.view)
        if not planner.view.steps or not callable(retire) or not callable(launch):
            raise ValueError("missing restart evidence or executor")
        slots = getattr(planner.capacity.port, "devices_per_host", None)
        if type(slots) is int and any(int(d) >= slots for d in self.layout.devices):
            raise ValueError("device outside host allocation")
        self.retire, self.launch = retire, launch
        if elastic is not None and not callable(elastic):
            raise ValueError("missing partition reader")
        self.elastic = elastic

    def partition(self, step):
        """An optional backend reads the live device mask and checkpoint index."""
        p = self.planner
        binding = dict(p.inbox.binding)
        evidence = self.elastic(dict(binding), p.view.checkpoint, step)
        return select(
            evidence,
            binding=binding,
            step=step,
            common=p.view.steps.common,
            samples=p.view.steps.samples,
            original=tuple(zip(self.layout.hosts, self.layout.devices)),
            resources=p.resources,
        )

    def run(self, activation, request, allocation):
        p, old = self.planner, self.layout
        hosts = tuple(activation["hosts"])
        allocation = tuple(allocation)
        partition = activation.get("partition")
        devices, groups = old.devices, old.groups
        if partition is None:
            old.check_target(hosts)
        else:
            devices = tuple(partition["devices"])
            groups = frozenset((a, tuple(rs)) for a, rs in partition["groups"])
        step = activation["checkpoint"]
        if (
            Layout.read(p.view) != old
            or p.view.candidate() != step
            or activation["attempt"] != p.view.attempt
            or activation["epoch"] != p.view.epoch + 1
            or activation["request"] != request.request_id
            or not set(hosts) <= set(allocation)
        ):
            raise ValueError("obsolete restart basis")
        # A newly unavailable device also invalidates a same-host restart.
        grow = getattr(p.capacity, "elastic_return", None) if partition else None
        check_devices = bool(grow) or (self.elastic is not None and (
            partition is not None or hosts == old.hosts
        ))

        def verify():
            if grow:
                if request is not p.capacity.move or not p.capacity.grant:
                    raise ValueError("missing replacement grant")
                return grow.partition(p, p.capacity.grant["new_host"], step)
            return self.partition(step)

        expected = verify() if check_devices else None
        if (expected[:2] if expected else None) != (
            (hosts, partition) if partition is not None else None
        ):
            raise ValueError("obsolete elastic partition")
        action = dict(
            activation,
            hosts=list(hosts),
            devices=list(devices),
            checkpoint_dir=str(p.view.checkpoint),
        )
        # An absent old worker still needs a positive fencing or exit witness.
        operation = "restart" if hosts == old.hosts else "replace"
        p.capacity.started(
            "shrink" if partition and not grow else operation, activation["request"], step
        )
        stopping = dict(
            action,
            old_epoch=p.view.epoch,
            old_instances=list(old.instances),
            hosts=list(old.hosts if partition else hosts),
            devices=list(old.devices),
        )
        # A shorter target cannot identify the writers in the old group.
        stopping.pop("partition", None)
        stopped = self.retire(deepcopy(stopping))
        cursor = stopped if isinstance(stopped, FencedGroup) else None
        if sorted(cursor.instances if cursor else stopped) != sorted(old.instances):
            raise ValueError("unfenced old group")
        # Fencing can take seconds. The earlier check cannot authorize a launch
        # on a changed allocation or with a checkpoint removed in the meantime.
        p.capacity.port.reconcile(request, list(allocation))
        from cluster_manager.monitor.checkpoint_evidence import checkpoint_files

        if not checkpoint_files(p.view.checkpoint / f"iter_{step:07d}"):
            raise ValueError("checkpoint disappeared during retirement")
        if check_devices and (
            p.inbox.binding != dict(attempt=request.attempt, epoch=request.epoch)
            or p.view.candidate() != step
            or verify() != expected
        ):
            raise ValueError("partition changed during retirement")
        if operation == "restart" and partition is None:
            high = max(step, p.view.steps.updated or 0)
            if (
                cursor and type(cursor.step) is int and type(cursor.batch) is int
                and cursor.batch > 0 and cursor.samples == cursor.step * cursor.batch
            ):
                high = max(high, cursor.step)
            action["restart"] = dict(
                job=p.manager.job_name, attempt=p.view.attempt,
                epoch=activation["epoch"], basis=step, high_water=high,
            )
        token, inbox, digests = self.launch(deepcopy(action))
        view = inbox.view
        layout = Layout.read(view)
        steps = view.steps
        if (
            token != activation["request"]
            or inbox.job != p.manager.job_name
            or inbox.root == p.root
            or view.attempt != p.view.attempt
            or view.epoch != activation["epoch"]
            or view.checkpoint != p.view.checkpoint
            or layout.hosts != hosts
            or layout.devices != devices
            or layout.groups != groups
            or set(old.instances) & set(layout.instances)
            or view.unavailable
            or not steps
            or steps.issue
            or steps.expected_load != step
            or view.loaded != step
        ):
            raise ValueError("unverified restart")
        conflict = getattr(inbox, "requirement_conflict", False) is True
        if (
            "restart" in action and len(view.exits) == view.world
            and steps.first_after_load is None and not inbox.pending_evidence()
        ):
            raise LocalRetryStopped(
                "unchanged_input_conflict" if conflict else "retry_no_progress"
            )
        if (
            view.exits or conflict or steps.first_after_load is None
            or steps.first_after_load <= step
        ):
            raise ValueError("unverified restart")
        if partition is not None:
            # The start cursor and global batch are invariant across reshards.
            samples = (
                partition["consumed_samples"]
                + (steps.common - step) * partition["global_batch"]
            )
            if steps.samples != samples or digests != dict(enumerate(expected[2])):
                raise ValueError("unverified elastic state or training cursor")
        if digests is not None:
            if set(digests) != set(range(view.world)):
                raise ValueError("incomplete shard proofs")
            for axis, members in groups:
                if axis == "DP":
                    values = {digests[i] for i in members}
                    if len(values) != 1 or not all(values):
                        raise ValueError("inconsistent replica shard")
        if "restart" in action:
            # Older callbacks return an observation-only inbox. Persist the
            # boundary before handing over decision authority in that case.
            from cluster_manager.runtime.sop import atomic_json

            path = inbox.root / "manifest.json"
            meta = json.loads(path.read_text())
            if "restart" not in meta:
                atomic_json(path, dict(meta, restart=action["restart"]))
            elif meta["restart"] != action["restart"]:
                raise ValueError("unverified restart history")
            inbox.retry_through = action["restart"]["high_water"]
        # The new inbox has proved the exact handoff. It can now feed progress
        # to the original operation, without inheriting any capacity authority.
        if (
            cursor and getattr(p, "reports", None)
            and type(cursor.batch) is int and cursor.batch > 0
            and steps.samples == steps.common * cursor.batch
            and (not partition or partition["global_batch"] == cursor.batch)
        ):
            owner = getattr(p.inbox, "impact_owner", None)
            p.reports.stopped(
                token, cursor.step, cursor.samples, cursor.batch,
                previous=owner.last if owner else None,
            )
            inbox.impact_owner = p.reports
        return dict(
            request=token,
            epoch=view.epoch,
            loaded=step,
            first=steps.first_after_load,
            instances=layout.instances,
            hosts=hosts,
            digests_checked=digests is not None,
        )
