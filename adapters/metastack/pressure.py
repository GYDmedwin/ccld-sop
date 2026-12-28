"""Aggregate same-pool one-node hard needs outside the scheduler lock."""

from collections import Counter, deque


class DemandWindow:
    """Replay in event order. Log all hard needs, even misses and local use.

    A restoration closes one outstanding need only on confirmed equivalent
    supply. A borrower returning is not an additional failure. Equal times:
    restore first, then record each new unit once, in stable order.
    """

    def __init__(self, width):
        if width <= 0:
            raise ValueError("positive history horizon required")
        self.width = width
        self.active = set()
        self.history = deque()
        self.counts = Counter()
        self.now = 0

    def _advance(self, now):
        if now < self.now:
            raise ValueError("out-of-order demand log")
        self.now = now
        while self.history and self.history[0][0] < now - self.width:
            _, k = self.history.popleft()
            self.counts[k] -= 1
            if not self.counts[k]:
                del self.counts[k]

    def need(self, now, identity):
        self._advance(now)
        if identity in self.active:
            raise ValueError("duplicate need")
        self.active.add(identity)
        k = len(self.active)
        self.history.append((now, k))
        self.counts[k] += 1
        return k

    def restore(self, now, identity):
        self._advance(now)
        self.active.remove(identity)

    def histogram(self, now):
        self._advance(now)
        return [self.counts[k] for k in range(1, max(self.counts, default=1) + 1)]


def report(revision, bins, goal=9900):
    """Only aggregated history and the service objective cross the RPC."""
    if not (0 < revision < 10**9 and 0 < goal <= 10000 and 0 < len(bins) <= 128):
        raise ValueError("invalid pressure snapshot")
    if any(type(n) is not int or n < 0 or n >= 10**7 for n in bins):
        raise ValueError("invalid demand bin")
    return f"SOP2:PRESSURE:{revision}:{goal}:" + ",".join(map(str, bins))
