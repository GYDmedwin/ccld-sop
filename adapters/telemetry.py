"""Device-local evidence. Keep raw readings and sensor coverage below the Job API."""

from collections import deque
import re
import time


def pci_address(value):
    if isinstance(value, str) and re.fullmatch(
        r"[\da-fA-F]{4}:[\da-fA-F]{2}:[\da-fA-F]{2}\.[0-7]", value
    ):
        return value.lower()


def _children(directory):
    try:
        return tuple(directory.iterdir())
    except OSError:
        return ()


def _raw(path):
    try:
        return path.read_bytes()
    except OSError:
        return None


def _number(raw):
    value = (raw or b"").strip()
    if value.isdigit() and len(value) <= 20:
        return int(value)


# The permissible range of power cap *settings* is not the active cap.
LIMITS = {
    "temp": ("max", "crit", "emergency"),
    "power": ("cap", "max", "crit", "average_max"),
}
# On the training GPUs even an idle device has a nonzero Throttler Status.
# Use the driver's per-reason history, never raw MHz or the Idle Limit counter.
THROTTLING = {
    "Hotspot": "thermal_throttle",
    "HBM": "thermal_throttle",
    "VRHot": "thermal_throttle",
    "PPT": "power_throttle",
}


def _limits(raw):
    text = (raw or b"").decode("ascii", errors="replace")
    return {
        name: int(value)
        for name, value in re.findall(r"\b(\w+)\s+Limit:\s*([0-9]{1,20})\b", text)
        if name in THROTTLING
    }


def _hwmon(files, checked):
    for name in sorted(files):
        match = re.fullmatch(r"(temp|power)([0-9]+)_(input|average|(?:[a-z_]+_)?alarm)", name)
        if not match:
            continue
        field, number, attribute = match.groups()
        prefix = field + number + "_"
        if (prefix + "fault" in files and _number(files[prefix + "fault"]) != 0) or (
            prefix + "enable" in files and _number(files[prefix + "enable"]) != 1
        ):
            continue
        if attribute.endswith("alarm"):
            value = _number(files[name])
            if value in (0, 1):
                checked.add(field + "_alarm")
                if value:
                    yield name, dict(value=value)
            continue
        for suffix in LIMITS[field]:
            if prefix + suffix not in files or (suffix == "average_max" and attribute != "average"):
                continue
            limit = _number(files[prefix + suffix])
            value = _number(files[name])
            if limit and value is not None:
                checked.add(prefix + suffix)
                if value >= limit:
                    yield name, dict(value=value, threshold=suffix, limit=limit)
                    break


def _pci(path):
    try:
        return pci_address(path.resolve(strict=True).name)
    except (OSError, RuntimeError):
        return None


def _absent(path):
    try:
        path.stat()
    except FileNotFoundError:
        return True
    except OSError:
        pass
    return False


class Sensors:
    """Record raw local inputs at the existing monitor cadence. Interpret on demand."""

    def __init__(self, root, interval):
        self.root = root
        self.bus = root / "bus/pci/devices"
        self.registered = {p.name for p in _children(self.bus)}
        self.devices = {}
        self.monitors = {}
        self.channels = {}
        self.checked = {}
        self.changed = set()
        self.interval = interval
        self.frames = deque(maxlen=3)  # baseline and two monitor periods
        for card in _children(root / "class/drm"):
            if re.fullmatch("card[0-9]+", card.name):
                self._add(card / "device", "gpu")
        for nic in _children(root / "class/infiniband"):
            ports = [
                nic.name + ":" + p.name for p in _children(nic / "ports") if p.name.isdecimal()
            ]
            if ports:
                self._add(nic / "device", "rdma", ports)
        for hwmon in _children(root / "class/hwmon"):
            if (_raw(hwmon / "name") or b"").strip() in (b"coretemp", b"k10temp"):
                self.devices[hwmon] = ("host", hwmon.name, [None])
                self._monitor(hwmon, hwmon)
        self.record()
        self.current = None

    def _add(self, device, source, ports=None):
        pci = _pci(device)
        if pci:
            self.devices[device] = (source, pci, ports or [pci])
            if source == "gpu":
                self._register(device / "pp_gfx_limit_info")
            for folder in _children(device / "hwmon"):
                self._monitor(device, folder)

    def _register(self, path):
        # Pin the actual PCI path so a recycled card ordinal cannot supply data.
        try:
            self.channels[path] = path.resolve(strict=True)
        except (OSError, RuntimeError):
            pass

    def _monitor(self, device, folder):
        # Discover useful channels once. Never sample an input just because it
        # exists, e.g. a power rail without a cap, threshold or alarm.
        files = {p.name for p in _children(folder)}
        names = {}
        for name in sorted(files):
            match = re.fullmatch(r"(temp|power)([0-9]+)_([a-z_]+)", name)
            if not match:
                continue
            field, number, attr = match.groups()
            prefix = field + number + "_"
            if attr.endswith("alarm"):
                names[name] = folder / name
            elif attr in LIMITS[field]:
                inputs = [prefix + k for k in ("input", "average") if prefix + k in files]
                if not inputs:
                    continue
                for key in [name, *inputs]:
                    names[key] = folder / key
            else:
                continue
            for flag in (prefix + "fault", prefix + "enable"):
                if flag in files:
                    names[flag] = folder / flag
        if names:
            self.monitors.setdefault(device, {})[folder] = names
            for path in names.values():
                self._register(path)

    def _read(self):
        raw = {path: _raw(target) for path, target in self.channels.items()}
        return time.time_ns(), raw

    def record(self):
        """Called by the node loop, never by a rank. No parsing or alarms here."""
        self.current = None
        now = time.monotonic()
        if not self.frames or now - self.last_record >= self.interval:
            self.current = self._read()
            self.frames.append(self.current)
            self.last_record = now

    def sample(self):
        self.checked = {}
        self.changed = set()
        current = self.current or self._read()
        oldest = current[0] - 2 * self.interval * 1_000_000_000
        recent = [(t, v) for t, v in self.frames if oldest <= t < current[0]]
        recent.append(current)
        for device, (source, pci, ids) in self.devices.items():
            checked = self.checked[pci] = set()
            if source != "host":
                if _pci(device) != pci:
                    self.changed.add(device)
                    # A failed read or a missing driver binding is insufficient.
                    present = {p.name for p in _children(self.bus) if pci_address(p.name)}
                    if (
                        pci in self.registered
                        and present
                        and pci not in present
                        and _absent(device)
                    ):
                        for ident in ids:
                            yield dict(
                                source=source,
                                device=ident,
                                path=str(device.relative_to(self.root)),
                                pci=pci,
                                before=True,
                                value=False,
                            )
                    continue
                checked.add("pci")
            path = device / "pp_gfx_limit_info"
            previous = {}
            for t, values in recent:
                if source == "gpu":
                    now = _limits(values.get(path))
                    for reason, value in now.items():
                        before = previous.get(reason)
                        if before is None or value < before:
                            continue
                        checked.add(reason)
                        if value > before:
                            yield dict(
                                source=source,
                                device=pci,
                                before=before,
                                value=value,
                                path=str(path.relative_to(self.root)),
                                reason=reason,
                                since_ns=last_ns,
                                observed_ns=t,
                            )
                    previous, last_ns = now, t
                for folder, names in self.monitors.get(device, {}).items():
                    for name, data in _hwmon({n: values.get(p) for n, p in names.items()}, checked):
                        for ident in ids:
                            yield dict(
                                source=source,
                                device=ident,
                                observed_ns=t,
                                path=str((folder / name).relative_to(self.root)),
                                **data,
                            )


def sensor_kind(item):
    """Derive a finding from the sensor observation, including on remote replies."""
    path = item["path"]
    source = item["source"]
    device = item.get("device")
    value = item.get("value")
    if source == "host" and device is None:
        prefix = r"class/"
    elif source == "gpu" and pci_address(device):
        prefix = r"class/drm/card[0-9]+/device/"
    elif source == "rdma" and isinstance(device, str) and re.fullmatch(r"[\w.-]+:\d+", device):
        prefix = "class/infiniband/" + re.escape(device.split(":")[0]) + "/device/"
    else:
        return None
    if source != "host" and re.fullmatch(prefix[:-1], path):
        pci = pci_address(item.get("pci"))
        if (
            pci
            and (source != "gpu" or pci == device)
            and item.get("before") is True
            and value is False
        ):
            return "device_missing"
    if type(value) is not int:
        return None
    if source == "gpu" and re.fullmatch(prefix + "pp_gfx_limit_info", path):
        before, reason = item.get("before"), item.get("reason")
        if type(before) is int and 0 <= before < value and isinstance(reason, str):
            return THROTTLING.get(reason)
    match = re.fullmatch(prefix + r"hwmon/hwmon\d+/(temp|power)\d+_([a-z_]+)", path)
    if not match:
        return None
    field, attribute = match.groups()
    if (attribute == "alarm" or attribute.endswith("_alarm")) and value == 1:
        return "temperature_alarm" if field == "temp" else "power_alarm"
    limit, threshold = item.get("limit"), item.get("threshold")
    if (
        attribute in ("input", "average")
        and (attribute == "average" or threshold != "average_max")
        and threshold in LIMITS[field]
        and type(limit) is int
        and 0 < limit <= value
    ):
        return "temperature_high" if field == "temp" else "power_limit"
