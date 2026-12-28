"""Fixed-layout checkpoint restart. The scheduler owns hosts, the CM owns ranks."""

from dataclasses import dataclass
import json
import os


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


class CheckpointRestart:
    """Site callbacks must stop all old writers and return fresh supervised evidence.

    retire(activation) returns the joined/fenced instance IDs, including prior
    exits. launch(activation) returns (request_id, new DecisionInbox, optional
    rank->digest map). Neither callback may allocate or release nodes.
    """

    def __init__(self, planner, retire, launch):
        self.planner = planner
        self.layout = Layout.read(planner.view)
        if not planner.view.steps or not callable(retire) or not callable(launch):
            raise ValueError("missing restart evidence or executor")
        slots = getattr(planner.capacity.port, "devices_per_host", None)
        if type(slots) is int and any(int(d) >= slots for d in self.layout.devices):
            raise ValueError("device outside host allocation")
        self.retire, self.launch = retire, launch

    def run(self, activation, request, allocation):
        p, old = self.planner, self.layout
        hosts = tuple(activation["hosts"])
        allocation = tuple(allocation)
        old.check_target(hosts)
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
        action = dict(
            activation,
            hosts=list(hosts),
            devices=list(old.devices),
            checkpoint_dir=str(p.view.checkpoint),
        )
        # An absent old worker still needs a positive fencing or exit witness.
        p.capacity.started(
            "restart" if hosts == old.hosts else "replace", activation["request"], step
        )
        stopping = dict(
            action,
            old_epoch=p.view.epoch,
            old_instances=list(old.instances),
            hosts=list(hosts),
            devices=list(old.devices),
        )
        stopped = tuple(self.retire(stopping))
        if sorted(stopped) != sorted(old.instances):
            raise ValueError("unfenced old group")
        # Fencing can take seconds. The earlier check cannot authorize a launch
        # on a changed allocation or with a checkpoint removed in the meantime.
        p.capacity.port.reconcile(request, list(allocation))
        from cluster_manager.monitor.checkpoint_evidence import checkpoint_files

        if not checkpoint_files(p.view.checkpoint / f"iter_{step:07d}"):
            raise ValueError("checkpoint disappeared during retirement")
        token, inbox, digests = self.launch(action)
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
            or layout.devices != old.devices
            or layout.groups != old.groups
            or set(old.instances) & set(layout.instances)
            or view.exits
            or view.unavailable
            or not steps
            or steps.issue
            or steps.expected_load != step
            or view.loaded != step
            or steps.first_after_load is None
            or steps.first_after_load <= step
        ):
            raise ValueError("unverified restart")
        if digests is not None:
            if set(digests) != set(range(view.world)):
                raise ValueError("incomplete shard proofs")
            for axis, members in old.groups:
                if axis == "DP":
                    values = {digests[i] for i in members}
                    if len(values) != 1 or not all(values):
                        raise ValueError("inconsistent replica shard")
        return dict(
            request=token,
            epoch=view.epoch,
            loaded=step,
            first=steps.first_after_load,
            instances=layout.instances,
            hosts=hosts,
            digests_checked=digests is not None,
        )
