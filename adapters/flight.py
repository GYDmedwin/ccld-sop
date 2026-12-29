"""Verify successive independent in-flight retries against both endpoints."""

from cluster_manager.runtime.balanced_health import BalancedHealth


class FlightHealth(BalancedHealth):
    def __init__(self, *, legacy=False):
        super().__init__()
        self.legacy = legacy
        self.expected = None
        self.grants = {}
        self.confirmed = None

    def expect_replay(self, cid, seq, src, dst, request):
        if cid in self.grants:
            self.invalid = True
            return
        self.expected = (cid, seq, src, dst, request)
        self.grants[cid] = self.expected

    @classmethod
    def from_command(cls, planner):
        from adapters.reroute import commands

        observer = cls()
        with (planner.root / "reroute.jsonl").open() as stream:
            for row in commands(stream, planner.inbox):
                if row["action"] == "WAIT":
                    continue
                r = row["report"]
                if row["action"] != "REPLAY" or r.get("kind") != "inflight":
                    raise ValueError("unbound replay")
                observer.expect_replay(
                    r["cid"], r["seq"], r["src"], r["dst"], row["request"]
                )
        return observer

    def assess(self, view):
        status = super().assess(view)
        repairs = status.get("repairs") or []
        if self.legacy or (not self.grants and not repairs):
            return status
        bad = dict(transport="unconfirmed", performance="insufficient")
        if status.get("transport") != "frames_repaired" or len(repairs) != len(
            self.grants
        ):
            return bad
        steps = {}
        for f in repairs:
            cid, seq = f["connection"], f["sequence"]
            grant = self.grants.get(cid)
            if (
                not grant
                or grant[:4] != (cid, seq, f["src"], f["dst"])
                or not all(
                    self.frames[cid, seq][k].get("request") == grant[4]
                    for k in ("replay", "acked", "delivered")
                )
            ):
                return bad
            steps[cid] = f["step"]
            f["request"] = grant[4]
        order = [steps[c] for c in self.grants]
        if any(b <= a for a, b in zip(order, order[1:])):
            return bad
        status["reroute_request"] = next(reversed(self.grants.values()))[4]
        self.confirmed = status["reroute_request"]
        self.expected = None
        return status
