"""Attempt-scoped, exceptional runtime evidence. No recovery or placement policy."""

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import replace
from uuid import uuid4
import json
import time

from adapters.hardware import HostProbe, ProbeWorker, SOURCES, finding_kind, pci_address
from adapters.probe_link import ProbeLink
from ccld_sop.runtime import HardwareEvidence, RuntimeEvent


INTERVAL_KINDS = {"gpu_ue", "memory_ue", "link_drop", "thermal_throttle", "power_throttle"}


def exit_key(row):
    return ("exit", row["rank"], row["instance"])


def transport_key(row):
    # The readback and any later switch describe the same next transfer.
    # Healthy peers may participate in both. Only IBV_QPS_ERR is evidence.
    event = row.get("event")
    boundary = event in ("qp_readback", "boundary_switch")
    if boundary:
        if type(row.get("status")) is not int or row["status"] != 6:
            return None
    elif event not in ("rx_cq_error", "failed"):
        return None
    seq = row.get("completed") if boundary else row.get("seq")
    if type(row.get("id")) is not int or type(seq) is not int or seq < 0:
        return None
    return ("transport", row["id"], seq + int(boundary))


def rdma_key(row):
    event = row.get("event")
    if event not in (
        "port_error",
        "port_active",
        "device_fatal",
        "qp_error",
        "cq_error",
        "wc_error",
        "observer_gap",
    ):
        return None
    if (
        any(
            type(row.get(k)) is not int or row[k] < 0
            for k in (
                "rank",
                "peer",
                "pid",
                "id",
                "port",
                "qp",
                "code",
                "vendor_err",
                "observed_ns",
            )
        )
        or not isinstance(row.get("nic"), str)
        or not row["observed_ns"]
    ):
        return None
    kind = "port" if event in ("port_error", "port_active") else event
    return ("rdma", row["id"], row["rank"], row["nic"], row["port"], kind, row["qp"])


class NodeRelay:
    """Piggyback node-local samples on the existing relay's outbound stream."""

    def __init__(self, root, job):
        self.root, self.job = root, job
        self.probe = HostProbe()
        self.starts = {}

    def sample_communication(self, request):
        if not isinstance(request, dict) or type(request.get("rank")) is not int:
            return
        start = self.starts.get(request["rank"])
        key = request.get("incident")
        if (
            not start
            or start.get("host") != self.probe.host
            or type(request.get("epoch")) is not int
            or type(request.get("pid")) is not int
            or any(
                request.get(k) != start.get(k)
                for k in ("job", "attempt", "epoch", "instance", "host", "pid")
            )
            or not isinstance(key, list)
            or len(key) not in (3, 5)
            or key[0] != "communication"
            or not isinstance(key[1], str)
            or not key[1]
            or not all(type(x) is int and x >= 0 for x in key[2:])
        ):
            return
        self.probe.report(self.root, start, key)

    def observe(self, row):
        rank = row.get("rank")
        if row.get("kind") == "process_start":
            self.starts[rank] = dict(row, job=self.job)
            return
        start = self.starts.get(rank)
        if (
            not start
            or row.get("pid") != start["pid"]
            or any(row.get(k, start[k]) != start[k] for k in ("instance", "attempt", "epoch"))
        ):
            return
        if row.get("kind") == "process_exit" and not row.get("planned"):
            key = exit_key(row)
        else:
            key = transport_key(row) or rdma_key(row)
        if key and row.get("event") != "port_active":
            try:
                self.probe.report(self.root, start, key)
            except OSError:
                # A lost optional node observation leaves hardware unknown.
                pass


class RuntimeEvents:
    """Full replacements keyed within one (job, attempt, epoch). Only changes emit."""

    LIMIT = 256

    def __init__(self, root, view, probe, job):
        self.root = root
        self.job = job
        self.view = view
        self.probe = probe
        self.worker = None
        self.items = OrderedDict()
        self.hardware = OrderedDict()
        self.starts = {}
        self.gaps = set()
        self.entries = {}
        self.gpus = {}
        self.changed = {}
        self.sent = {}
        self.awaiting_entry = set()
        self.reported_gaps = set()
        self.skew_changed = False

    def _first_entries(self):
        # Reuse the runtime's existing overlap analysis, within one host clock.
        hosts = {}
        for sample in self.view.skews.values():
            group = {self.view.instances.get(r, {}).get("host") for r in sample["comm_members"]}
            if len(group) == 1 and None not in group:
                hosts.setdefault(next(iter(group)), []).append(sample)
        for samples in hosts.values():
            for interval in self.view.skew_intervals(samples):
                if len(interval["observed_groups"]) > 1:
                    entry = interval["first_late_entry"]
                    yield ("communication", *self.view.operation_key(entry))

    @contextmanager
    def background_probe(self):
        """Keep decisions and late evidence merging on the job event loop."""
        if self.worker is not None or self.probe is None:
            raise RuntimeError("requires one local probe")
        self.worker = ProbeWorker(self.probe)
        try:
            yield
        finally:
            self.worker.close(self)
            self.worker = None

    def take(self):
        """Coalesce a batch and expose just the fields needed by the job."""
        if self.worker:
            self.worker.collect(self)
        updates = []
        first = set(self._first_entries()) if self.skew_changed else set()
        self.skew_changed = False
        for key in first:
            if key in self.items and key not in self.sent:
                self.changed[key] = None
        for key in self.awaiting_entry:
            if self._entry(self.items[key]["entry"]) is not None:
                self.changed[key] = None
        for key in self.changed:
            row = self.items[key]
            old = self.sent.get(key)
            if row["symptom"] == "entry_skew" and key not in first and not old:
                continue
            event = self._event(key, row, old)
            if event == old or (
                old
                and self.changed[key] == "hardware"
                and replace(event, common_update=old.common_update) == old
            ):
                continue
            if old:
                event = replace(event, version=old.version + 1)
            if event.symptom == "wait" and event.step is None and "entry" in row:
                self.awaiting_entry.add(key)
            else:
                self.awaiting_entry.discard(key)
            self.sent[key] = event
            updates.append(event)
        self.changed.clear()
        if self.worker:
            self.worker.submit(self)
        if self.gaps - self.reported_gaps:
            self.reported_gaps.update(self.gaps)
            updates.append(
                RuntimeEvent(
                    uuid4().hex,
                    1,
                    time.time_ns(),
                    "observation_gap",
                    None,
                    (),
                    None,
                    self.view.steps.updated if self.view.steps else None,
                )
            )
        return tuple(updates)

    def _event(self, key, row, old):
        kind = row["symptom"]
        operation = row.get("operation", {})
        entry = row.get("entry", {})
        evidence = operation or entry
        # A pending endpoint may not yet identify a rank. Preserve the
        # verified late entrant for that same operation and membership.
        if (
            entry
            and operation
            and not operation["global_roots"]
            and operation["parallel_domain"] == entry["parallel_domain"]
            and operation["comm_members"] == entry["comm_members"]
        ):
            evidence = entry
        ranks = tuple(evidence.get("global_roots", row["members"]))
        axis = evidence.get("parallel_domain", row.get("parallel_domain"))
        step = row.get("delivery_step")
        if entry:
            step = self._entry(entry) or (old.step if old else None)
        code = None
        if kind == "wait":
            kind = "wait" if row["waiting"] else "wait_cleared"
        elif kind == "process_exit":
            code = self.view.exits[ranks[0]]["code"]
        elif kind == "rdma":
            kind = row["rdma"]["event"]
            ranks = (row["rdma"]["rank"],)
        elif kind == "transport":
            kind = "transfer_confirmed" if row.get("delivered") else "transport_error"
            ranks = tuple(sorted(int(r) for r in row.get("endpoints", {})))
        if not step and kind == "input_gap":
            step = row.get("reported_step")
        common = self.view.steps.updated if self.view.steps else None
        stamp = (
            row.get("rdma", {}).get("observed_ns")
            or row.get("resolved_ns")
            or row.get("observed_ns")
        )
        return RuntimeEvent(
            old.event_id if old else uuid4().hex,
            old.version if old else 1,
            stamp,
            kind,
            axis,
            ranks,
            step,
            common,
            self._support(key, row, ranks),
            code,
        )

    def begin_batch(self):
        if self.probe and not self.worker:
            self.probe.begin_batch()
        self.entries.clear()

    def _entry(self, event):
        """Look up a local training marker only at a verified same-host entry."""
        members = event.get("comm_members", [])
        roots = event.get("global_roots", [])
        t = event.get("first_mono_ns")
        if (
            event.get("evidence_scope") != "same_host_pair"
            or len(members) != 2
            or len(roots) != 1
            or roots[0] not in members
            or type(t) is not int
            or t <= 0
        ):
            return
        rank = next(r for r in members if r != roots[0])
        proc = self.view.instances.get(rank)
        if (
            not proc
            or not proc["host"]
            or self.view.instances.get(roots[0], {}).get("host") != proc["host"]
        ):
            return
        # Existing optional training trace. Never consume the transport reader's
        # offset, scan a whole training run, or treat the last log as this step.
        if rank not in self.entries:
            self.entries[rank] = []
            path = self.root / f"worker-{rank}.jsonl"
            try:
                with path.open("rb") as f:
                    layout = json.loads(f.readline())
                    if (
                        layout.get("event") != "layout"
                        or layout.get("rank") != rank
                        or layout.get("instance", proc["instance"]) != proc["instance"]
                        or layout.get("pid") != proc["pid"]
                    ):
                        return
                    size = f.seek(0, 2)
                    f.seek(max(0, size - 262144))
                    f.readline()  # layout or a possibly partial first line
                    for line in f:
                        if not line.endswith(b"\n"):
                            break
                        row = json.loads(line)
                        if row.get("event") not in ("enter", "update"):
                            continue
                        if (
                            row.get("rank") != rank
                            or row.get("worker_pid", proc["pid"]) != proc["pid"]
                            or type(row.get("mono")) is not int
                            or type(row.get("step")) is not int
                        ):
                            self.entries[rank].clear()
                            return
                        self.entries[rank].append(row)
            except (OSError, ValueError, AttributeError):
                self.entries[rank].clear()
        for row in reversed(self.entries[rank]):
            if row["mono"] <= t:
                if (
                    row["event"] == "enter"
                    and row.get("members") == members
                    and row.get("axis") == event["parallel_domain"].lower()
                    and row["step"] > 0
                ):
                    return row["step"]
                break

    def _gpu(self, rank):
        if rank not in self.gpus:
            try:
                with (self.root / f"worker-{rank}.jsonl").open("rb") as trace:
                    layout = json.loads(trace.readline())
                proc = self.view.instances[rank]
                if (
                    layout.get("event") == "layout"
                    and layout.get("rank") == rank
                    and layout.get("pid") == proc["pid"]
                    and layout.get("instance") == proc["instance"]
                ):
                    self.gpus[rank] = pci_address(layout.get("gpu_pci"))
            except (OSError, ValueError, AttributeError):
                return
        return self.gpus.get(rank)

    def _support(self, key, row, ranks):
        """Forward host evidence or evidence for the implicated GPU or port."""
        found = set()
        endpoints = row.get("endpoints", {})
        rdma = row.get("rdma")
        if rdma:
            endpoints = {str(rdma["rank"]): rdma}
            if rdma["event"] in ("device_fatal", "port_error"):
                host = self.view.instances[rdma["rank"]]["host"]
                found.add(
                    HardwareEvidence(
                        host,
                        f"{rdma['nic']}:{rdma['port']}",
                        rdma["event"],
                        rdma["observed_ns"],
                    )
                )
        hosts = {self.view.instances.get(r, {}).get("host") for r in ranks}
        for host in hosts - {None}:
            sample = self.hardware.get((key, host))
            # The same port can go down, up and down again within one incident.
            if sample and rdma and sample["observed_ns"] < rdma["observed_ns"]:
                sample = None
            if self.probe and host == self.probe.host and not sample:
                if self.worker:
                    self.worker.request(key, (rdma or {}).get("observed_ns", 0))
                else:
                    sample = self._attach(key, self.probe.sample())
            elif (
                self.probe
                and not sample
                and key[0] == "communication"
                and (row.get("waiting") or row["symptom"] in ("slow", "entry_skew"))
                and host not in row.get("requested", ())
            ):
                # Ask once per incident and host. Do not delay the first version.
                rank = next(r for r in ranks if self.view.instances.get(r, {}).get("host") == host)
                try:
                    ProbeLink.request(self.root, self.job, self.view, rank, key)
                except OSError:
                    pass
                row.setdefault("requested", set()).add(host)
            if not sample:
                continue
            for item in sample["findings"]:
                source = item["source"]
                device = item.get("device")
                kind = finding_kind(item)
                if not kind:
                    continue
                observed = item.get("observed_ns", sample["observed_ns"])
                if source == "gpu":
                    if not device or not any(
                        self.view.instances.get(r, {}).get("host") == host
                        and observed >= self.starts.get(r, 0)
                        and self._gpu(r) == device
                        for r in ranks
                    ):
                        continue
                elif source == "rdma":
                    if not any(
                        self.view.instances.get(int(r), {}).get("host") == host
                        and observed >= self.starts.get(int(r), 0)
                        and device == f"{e.get('nic')}:{e.get('port')}"
                        for r, e in endpoints.items()
                    ):
                        continue
                elif not any(
                    self.view.instances.get(r, {}).get("host") == host
                    and observed >= self.starts.get(r, 0)
                    for r in ranks
                ):
                    continue
                since = item.get("since_ns", sample["since_ns"]) if kind in INTERVAL_KINDS else None
                found.add(HardwareEvidence(host, device, kind, observed, since))
        return tuple(sorted(found, key=lambda f: (f.host, f.kind, f.device or "")))

    def _store(self, key, row):
        if self.items.get(key) == row:
            return
        self.items[key] = row
        self.items.move_to_end(key)
        self.changed[key] = None
        if len(self.items) > self.LIMIT:
            # Preserve outstanding waits across bursts of short-lived observations.
            evicted = next(
                (
                    k
                    for k, v in self.items.items()
                    if not v.get("waiting")
                    and (k not in self.changed or v["symptom"] == "entry_skew")
                ),
                next(iter(self.items)),
            )
            previous = self.items.pop(evicted)
            if previous.get("waiting") or (
                evicted in self.changed and previous["symptom"] != "entry_skew"
            ):
                self.gaps.add("observation_window")
            self.changed.pop(evicted, None)
            self.sent.pop(evicted, None)
            self.awaiting_entry.discard(evicted)

    def _emit(self, key, symptom, members, stamp=None, **changes):
        old = self.items.get(key)
        row = (
            dict(old)
            if old
            else dict(observed_ns=stamp if type(stamp) is int and stamp > 0 else None)
        )
        row.update(symptom=symptom, members=sorted(members), **changes)
        self._store(key, row)

    def _attach(self, key, sample):
        host = sample["host"]
        row = self.items.get(key)
        # A delayed sample predating the driver's latest event on that host
        # must not trigger a new revision, even if training has advanced.
        if row and sample["observed_ns"] < row.get("rdma", {}).get("observed_ns", 0):
            return
        before = self.hardware.get((key, host))
        if before and sample["observed_ns"] <= before["observed_ns"]:
            return
        self.hardware[key, host] = sample
        if len(self.hardware) > self.LIMIT:
            self.hardware.popitem(last=False)
        if row:
            self.changed.setdefault(key, "hardware")
        return sample

    def observe_hardware(self, msg):
        """Accept an asynchronous observation only from a registered host instance."""
        rank = msg.get("rank")
        if type(rank) is not int or rank not in self.view.instances:
            return
        proc = self.view.instances[rank]
        key = msg.get("incident")
        stamp = msg.get("observed_ns")
        if (
            msg.get("attempt") != self.view.attempt
            or type(msg.get("epoch")) is not int
            or msg["epoch"] != self.view.epoch
            or type(msg.get("pid")) is not int
            or any(msg.get(k) != proc[k] for k in ("instance", "host", "pid"))
            or not isinstance(key, list)
            or not key
            or any(type(x) not in (int, str) for x in key)
            or type(stamp) is not int
            or type(msg.get("since_ns")) is not int
            or not 0 < msg["since_ns"] <= stamp
            or stamp < self.starts.get(rank, 0)
            or not isinstance(msg.get("coverage"), dict)
            or set(msg["coverage"]) != set(SOURCES)
            or any(c not in ("observed", "unknown", "partial") for c in msg["coverage"].values())
            or not isinstance(msg.get("findings"), list)
            or not all(
                finding_kind(f)
                and msg["coverage"][f["source"]] != "unknown"
                and type(f.get("observed_ns", stamp)) is int
                and type(f.get("since_ns", 1)) is int
                and 0 < f.get("since_ns", 1) <= f.get("observed_ns", stamp) <= stamp
                for f in msg["findings"]
            )
        ):
            return
        key = tuple(key)
        if key[0] == "communication" and proc["host"] not in self.items.get(key, {}).get(
            "requested", ()
        ):
            return
        self._attach(
            key,
            {k: msg[k] for k in ("host", "observed_ns", "since_ns", "coverage", "findings")},
        )

    def communication(self, event, stamp):
        operation_key = self.view.operation_key(event)
        key = ("communication", *operation_key)
        kind = event["kind"]
        old = self.items.get(key, {})
        if kind == "resolved":
            if old and old.get("operation_wait"):
                self._store(
                    key,
                    dict(
                        old,
                        operation_wait=False,
                        waiting=old.get("entry_wait", False),
                        resolved_ns=stamp if not old.get("entry_wait") else None,
                    ),
                )
            return
        if kind in ("detected", "undetermined"):
            # Raw detector candidates stay in the existing runtime view. They
            # cannot replace stronger evidence or settle an outstanding wait.
            return
        entry = kind.startswith("entry_")
        axis = event["parallel_domain"]
        members = event.get("comm_members", [])
        if axis != "unknown" and not members and event["comm_hash"] in self.view.exact:
            members = list(self.view.exact[event["comm_hash"]][1])
        if not all(type(r) is int and 0 <= r < self.view.world for r in members) or len(
            set(members)
        ) != len(members):
            members = []
        if not isinstance(axis, str) or axis == "unknown" or not members:
            members = []
        data = dict(
            parallel_domain=axis if isinstance(axis, str) else "unknown",
            global_roots=[r for r in event["global_roots"] if r in members],
            comm_members=members,
        )
        if entry:
            if kind == "entry_skew":
                self.skew_changed = True
            if kind == "entry_joined" and not old:
                return
            data.update(
                evidence_scope=event.get("evidence_scope"),
                first_mono_ns=event.get("first_mono_ns"),
            )
            change = dict(entry=data, entry_wait=kind in ("entry_wait", "entry_interrupted"))
        else:
            # A slow hint cannot clear a wait on the same operation.
            active = operation_key in self.view.alerts
            if active and kind in ("S1", "S2"):
                return
            change = dict(operation=data, operation_wait=active)
        waiting = any(change.get(k, old.get(k, False)) for k in ("entry_wait", "operation_wait"))
        symptom = "wait" if waiting else old.get("symptom", "entry_skew" if entry else "slow")
        if not waiting and old.get("waiting"):
            change["resolved_ns"] = stamp
        if kind in ("S1", "S2") and not waiting:
            symptom = "slow"
        self._emit(
            key, symptom, members or old.get("members", []), stamp, waiting=waiting, **change
        )

    def process(self, msg):
        rank = msg.get("rank")
        if type(rank) is not int or rank not in self.view.instances:
            return
        proc = self.view.instances[rank]
        if proc["instance"] != msg.get("instance") or proc["pid"] != msg.get("pid"):
            return
        if msg["kind"] == "process_start" and type(msg.get("observed_ns")) is int:
            self.starts.setdefault(rank, msg["observed_ns"])
        if rank in self.view.exits:
            exited = self.view.exits[rank]
            self._emit(exit_key(exited), "process_exit", [rank], exited["observed_ns"])
        if msg["kind"] == "process_start":
            for key, row in self.items.items():
                if rank in row["members"]:
                    self.changed[key] = None

    def transport(self, row):
        key = transport_key(row)
        if key is None:
            return
        rank, peer = row.get("rank"), row.get("peer")
        if (
            type(rank) is not int
            or type(peer) is not int
            or rank not in self.view.instances
            or type(row.get("pid")) is not int
            or self.view.instances[rank]["pid"] != row["pid"]
            or ("DP", tuple(sorted((rank, peer)))) not in self.view.groups
        ):
            return
        if self.items.get(key, {}).get("delivered"):
            return
        ends = dict(self.items.get(key, {}).get("endpoints", {}))
        # Older readbacks can lack a device name. A delayed copy must not
        # erase a known endpoint or drop its attached hardware evidence.
        if str(rank) not in ends or (row.get("nic") and row.get("port")):
            ends[str(rank)] = dict(nic=row.get("nic"), port=row.get("port"))
        self._emit(
            key,
            "transport",
            [rank, peer],
            endpoints=ends,
            delivered=False,
            parallel_domain="DP",
        )

    def rdma(self, row):
        key = rdma_key(row)
        if not key:
            return
        rank, peer = row["rank"], row["peer"]
        proc = self.view.instances.get(rank)
        if (
            not proc
            or row.get("instance") != proc["instance"]
            or row["pid"] != proc["pid"]
            or row["observed_ns"] < self.starts.get(rank, 0)
            or ("DP", tuple(sorted((rank, peer)))) not in self.view.groups
        ):
            return
        old = self.items.get(key)
        if old and old["rdma"]["observed_ns"] >= row["observed_ns"]:
            return
        if row["event"] == "port_active" and not old:
            return
        data = {k: row[k] for k in ("rank", "nic", "port", "event", "observed_ns")}
        self._emit(key, "rdma", [rank, peer], row["observed_ns"], rdma=data, parallel_domain="DP")

    def repairs(self, health):
        if health.get("transport") != "frames_repaired":
            return
        for repair in health.get("repairs", []):
            key = ("transport", repair["connection"], repair["sequence"])
            self._emit(
                key,
                "transport",
                repair["dp"],
                delivered=True,
                parallel_domain="DP",
                delivery_step=repair["step"],
            )

    def training(self, kind, step=None, rank=None, stamp=None):
        if type(step) is not int:
            step = None
        ranks = [rank] if type(rank) is int and rank in self.view.instances else []
        key = ("training", kind, step, *ranks)
        self._emit(key, kind, ranks, stamp, reported_step=step)
