"""Certificates for a drained step boundary, distinct from in-flight replay."""

from cluster_manager.runtime.rail_health import RailHealth
from cluster_manager.runtime.balanced_health import BalancedHealth


class BoundaryHealth(RailHealth):
    def __init__(self):
        super().__init__()
        self.boundaries = {}
        self.expected = None
        self.grants = {}
        self.confirmed = None

    def expect_reroute(self, pairs, after, request):
        self.expected = ({tuple(pair) for pair in pairs}, after, request)
        self.grants[request] = self.expected

    @classmethod
    def from_command(cls, planner):
        """A new observer at the checkpoint must verify the original job command."""
        from adapters.route_worker import validate

        from adapters.reroute import commands

        observer = cls()
        with (planner.root / "reroute.jsonl").open() as stream:
            for command in commands(stream, planner.inbox):
                if command["action"] == "WAIT":
                    continue
                report = command["report"]
                if not validate(command, report):
                    raise ValueError("unbound communication command")
                observer.expect_reroute(
                    command["pairs"], report["after"], command["request"]
                )
        if not observer.expected:
            raise ValueError("unbound communication command")
        return observer

    def add(self, kind, row):
        if kind == "transport":
            if row["event"] == "boundary_switch":
                if self.boundaries.setdefault((row["id"], row["rank"]), row) != row:
                    self.invalid = True
            # The stationary side uses its original HCA on every path.
            if len(set(row["lids"])) == 1:
                if not (
                    sum(row["hca_bytes"])
                    == row["hca_bytes"][row["primary"]]
                    == row["primary_bytes"] + row["backup_bytes"]
                ):
                    self.invalid = True
            elif not BalancedHealth.valid(row):
                self.invalid = True
        super().add(kind, row)

    def repairs(self, view, pairs):
        if not self.boundaries:
            return None if self.expected or self.frames else []
        out = []
        for cid in {cid for cid, r in self.boundaries}:
            sides = [v for (c, r), v in self.boundaries.items() if c == cid]
            if len(sides) != 2 or {s["status"] for s in sides} != {3, 6}:
                return None
            failure = next(s for s in sides if s["status"] == 6)
            pair = tuple(sorted(s["rank"] for s in sides))
            if pair not in pairs or len(set(failure["lids"])) != 4:
                return None
            seq = failure["completed"] + 1
            f = self.frames.get((cid, seq), {})
            if set(f) != {"acked", "delivered"}:
                return None
            for s in sides:
                r = s["rank"]
                setup = self.edges.get((cid, r))
                done = f["acked" if s["tx"] else "delivered"]
                if (
                    not setup
                    or s["pid"] != view.instances[r]["pid"]
                    or s["posted"] != seq - 1
                    or s["completed"] != seq - 1
                    or s["backup_bytes"]
                    or done["completed"] != seq
                    or done["bytes"] <= 0
                    or done["backup_bytes"] != done["bytes"]
                    or s["mono"] > done["mono"]
                    or done["lane"] != 1
                    or s["peer"] != pair[1 - pair.index(r)]
                    or s["primary"] != failure["primary"]
                    or any(
                        s[k] != setup[k] or s[k] != done[k]
                        for k in (
                            "rank",
                            "peer",
                            "pid",
                            "tx",
                            "primary",
                            "paths",
                            "lids",
                        )
                    )
                ):
                    return None
            tx, rx = f["acked"], f["delivered"]
            if tx["tag"] != rx["tag"] or tx["bytes"] != rx["bytes"]:
                return None
            out.append(
                dict(
                    connection=cid,
                    sequence=seq,
                    src=tx["rank"],
                    dst=rx["rank"],
                    dp=list(pair),
                    primary=failure["primary"],
                    fault_rank=failure["rank"],
                    size=tx["bytes"],
                    ack=tx["mono"],
                    delivered=rx["mono"],
                    method="drained_boundary",
                )
            )
        directions = {(x["src"], x["dst"]) for x in out}
        if len(out) != len(directions):
            return None
        if self.expected:
            targets = set().union(*(g[0] for g in self.grants.values()))
            actual = {(x["src"], x["dst"]) for x in out if x["src"] == x["fault_rank"]}
            if (
                directions != targets | {(b, a) for a, b in targets}
                or actual != targets
            ):
                return None
        elif len(out) != 4:
            return None  # Historical baseline without a job command.
        return sorted(out, key=lambda x: x["src"])

    def assess(self, view):
        result = super().assess(view)
        result.pop("sending_ranks", None)
        if self.expected and result.get("repairs"):
            by_pair = {}
            last = 0
            for targets, after, request in self.grants.values():
                if after <= last:
                    return dict(transport="unconfirmed", performance="insufficient")
                last = after
                for pair in targets:
                    key = tuple(sorted(pair))
                    if key in by_pair:
                        return dict(transport="unconfirmed", performance="insufficient")
                    by_pair[key] = after + 1, request
            for item in result["repairs"]:
                step, request = by_pair[tuple(item["dp"])]
                if item["step"] != step:
                    return dict(transport="unconfirmed", performance="insufficient")
                item["request"] = request
            result["reroute_request"] = self.expected[2]
        for item in result.get("repairs", []):
            for r in [item["src"], item["dst"]]:
                edge = item["connection"], r
                now = self.cursor[edge]
                if now["primary_bytes"] != self.boundaries[edge]["primary_bytes"]:
                    return dict(transport="unconfirmed", performance="insufficient")
        if result.get("reroute_request"):
            self.confirmed = result["reroute_request"]
        return result
