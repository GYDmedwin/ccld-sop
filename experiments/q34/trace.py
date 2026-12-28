"""Walk the previous InfiniteHBD-Trace intervals without leaking future repairs."""

import hashlib, heapq, importlib.util, json
from tools.prepare_metastack import ROOT
from adapters.metastack.pressure import DemandWindow

SOURCE = ROOT.parent / "outputs/CCLD-Standby"
spec = importlib.util.spec_from_file_location(
    "historical_standby", SOURCE / "replay.py"
)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
DAY = old.DAY
SPLIT = 175
END = 349
HORIZON = 30
GOAL = 9900


def spans():
    data = (SOURCE / "fault_trace.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != old.ORIGINAL:
        raise ValueError("historical trace has changed")
    return old.intervals(json.loads(data))


def timeline(refill=1, width=HORIZON, periods=None, end=END):
    """Half-open days. Mature restorations only, including across boundaries."""
    seq = spans() if periods is None else periods
    tracker = DemandWindow(width * DAY)
    idx = 0
    due = []

    def restore(t):
        while due and due[0][0] <= t:
            finish, identity = heapq.heappop(due)
            tracker.restore(finish, identity)

    for day in range(end):
        start = day * DAY
        restore(start)
        bins = tracker.histogram(start)
        busy = len(tracker.active)
        arrivals = []
        while idx < len(seq) and seq[idx][0] < start + DAY:
            t, u = seq[idx]
            restore(t)
            depth = tracker.need(t, idx)
            arrivals.append((t, depth))
            deadline = min(t + refill * old.HOUR, u) if refill else u
            heapq.heappush(due, (deadline, idx))
            idx += 1
        yield day, bins, busy, arrivals


def snapshots():
    return {
        str(day): bins for day, bins, _, _ in timeline(end=264) if day in (262, 263)
    }
