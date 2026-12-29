"""Node-local, read-only evidence for the Runtime -> Job exception path."""

import json
import os
from pathlib import Path
import re
import socket
import time

from adapters.telemetry import Sensors, pci_address, sensor_kind


# Only direct observations. Never interpret utilization or timeout text as a fault.
# Device names are physical observations on a host, not local training ordinals.
SOURCES = {
    "host": ("devices/system/edac/mc/mc*/ue_count",),
    "gpu": ("class/drm/card[0-9]*/device/ras/*_err_count",),
    "rdma": (
        "class/infiniband/*/ports/*/state",
        "class/infiniband/*/ports/*/counters/link_downed",
    ),
}


def gpu_address(device):
    """Resolve an already initialized HIP device once, inside the worker."""
    import ctypes

    for name in (None, "libamdhip64.so"):
        try:
            lib = ctypes.CDLL(name, mode=os.RTLD_NOLOAD if name else 0)
            buf = ctypes.create_string_buffer(32)
            if lib.hipDeviceGetPCIBusId(buf, len(buf), int(device)) == 0:
                return pci_address(buf.value.decode("ascii"))
        except (AttributeError, OSError, ValueError, TypeError):
            continue


def device_for(root, path, source):
    if source == "gpu":
        try:
            return pci_address(path.parents[1].resolve(strict=True).name)
        except (OSError, RuntimeError):
            return None
    if source == "rdma":
        parts = path.relative_to(root).parts
        return f"{parts[2]}:{parts[4]}"
    return None


def _read(path):
    try:
        value = path.read_text().strip()
        if path.name == "state":
            # The driver exposes the physical port's current logical state.
            return value if value in ("1: DOWN", "4: ACTIVE") else None
        if path.name.endswith("_err_count"):
            match = re.search(r"^ue:\s*(\d+)$", value, re.M)
            return int(match[1]) if match else None
        return int(value) if value.isdecimal() else None
    except (OSError, ValueError):
        return None


def finding_kind(item):
    """Validate the path, identity and evidence before assigning a Job-visible kind."""
    if not isinstance(item, dict) or not isinstance(item.get("path"), str):
        return None
    path = Path(item["path"])
    source = item.get("source")
    if source not in tuple(SOURCES) or path.is_absolute() or ".." in path.parts:
        return None
    if not any(len(path.parts) == len(Path(p).parts) and path.match(p) for p in SOURCES[source]):
        return sensor_kind(item)
    device = item.get("device")
    if source == "host" and device is not None:
        return None
    if source == "rdma" and device != device_for(Path("."), path, source):
        return None
    if source == "gpu" and device is not None and not pci_address(device):
        return None
    if path.name == "state":
        return "port_down" if item.get("value") == "1: DOWN" else None
    if (
        type(item.get("before")) is int
        and type(item.get("value")) is int
        and 0 <= item["before"] < item["value"]
    ):
        return {"host": "memory_ue", "gpu": "gpu_ue", "rdma": "link_drop"}[source]


class HostProbe:
    """Record locally on the existing heartbeat. Only analyze exceptional batches."""

    def __init__(self, root=Path("/sys")):
        self.host = socket.gethostname()
        self.root = Path(root)
        self.paths = {}
        for source, patterns in SOURCES.items():
            for pattern in patterns:
                try:
                    for path in self.root.glob(pattern):
                        self.paths[path] = source
                except OSError:
                    continue
        self.baseline = {p: _read(p) for p in self.paths}
        try:
            interval = max(1, int(os.getenv("INTERVAL_MONITOR", "60")))
        except ValueError:
            interval = 60
        self.sensors = Sensors(self.root, interval)
        self.since_ns = time.time_ns()
        self.cached = None

    def begin_batch(self):
        self.cached = None
        self.sensors.record()

    def sample(self):
        if self.cached is not None:
            return self.cached
        seen = set()
        gaps = set()
        findings = []
        # Keep only the last observation of each kind, even if multiple
        # sensors on one card or successive readings crossed the same limit.
        latest = {}
        for item in self.sensors.sample():
            kind = finding_kind(item)
            if kind:
                seen.add(item["source"])
                latest[item["device"], kind] = item
        findings.extend(latest.values())
        for path, source in self.paths.items():
            # A class name can be reused after unbind. Do not difference
            # counters on two distinct devices, even if the path is unchanged.
            current = _read(path)
            if self.sensors.changed and source != "host":
                device = self.root.joinpath(*path.relative_to(self.root).parts[:3]) / "device"
                if device in self.sensors.changed:
                    current = None
            before = self.baseline[path]
            self.baseline[path] = current
            if current is None:
                gaps.add(source)
                continue
            if path.name == "state":
                if current == "4: ACTIVE":
                    seen.add(source)
                    continue
            elif before is None or current < before:
                gaps.add(source)
                continue
            elif current == before:
                seen.add(source)
                continue
            seen.add(source)
            findings.append(
                dict(
                    source=source,
                    path=str(path.relative_to(self.root)),
                    device=device_for(self.root, path, source),
                    before=before,
                    value=current,
                )
            )
        self.cached = dict(
            host=self.host,
            since_ns=self.since_ns,
            observed_ns=time.time_ns(),
            coverage={
                s: ("unknown" if s not in seen else "partial" if s in gaps else "observed")
                for s in SOURCES
            },
            findings=findings,
        )
        self.since_ns = self.cached["observed_ns"]
        return self.cached

    def report(self, root, identity, key):
        """A relay may deliver this frame later than the triggering symptom."""
        if identity.get("host") != self.host:
            return
        instance = identity["instance"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", instance):
            return
        scope = {s: identity[s] for s in ("job", "rank", "pid", "instance", "attempt", "epoch")}
        row = dict(**scope, **self.sample(), incident=list(key))
        folder = root / "hardware"
        folder.mkdir(exist_ok=True)
        with (folder / (instance + ".jsonl")).open("a") as out:
            print(json.dumps(row, separators=(",", ":")), file=out)


class ProbeWorker:
    """One owner for blocking device reads. The job thread owns incident state."""

    def __init__(self, probe):
        from concurrent.futures import ThreadPoolExecutor

        self.probe = probe
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hardware")
        self.future = None
        self.active = {}
        self.pending = {}

    def request(self, key, stamp):
        if self.active.get(key) != stamp:
            self.pending[key] = stamp

    def _read_batch(self, exception):
        self.probe.begin_batch()
        if exception:
            return self.probe.sample()

    def submit(self, events):
        # Coalesce heartbeats while a device is slow. At most one in-flight
        # batch plus one set of incident keys, never a backlog of timer events.
        if self.future is None:
            self.active = {k: t for k, t in self.pending.items() if k in events.items}
            self.pending.clear()
            self.future = self.pool.submit(self._read_batch, bool(self.active))

    def collect(self, events, *, drain=False):
        if self.future is None or (not drain and not self.future.done()):
            return
        try:
            sample = self.future.result()
        except Exception:
            # A failed hardware read cannot establish device health.
            events.gaps.add("hardware_stream")
        else:
            if sample is not None:
                for key, stamp in self.active.items():
                    row = events.items.get(key)
                    if row and row.get("rdma", {}).get("observed_ns", 0) == stamp:
                        events._attach(key, sample)
        self.active.clear()
        self.future = None

    def close(self, events):
        try:
            self.collect(events, drain=True)
            if self.pending:
                self.submit(events)
                self.collect(events, drain=True)
        finally:
            self.pool.shutdown()
