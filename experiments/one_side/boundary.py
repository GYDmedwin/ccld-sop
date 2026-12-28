"""Certificates for a drained step boundary, distinct from in-flight replay."""

from cluster_manager.runtime.rail_health import RailHealth
from cluster_manager.runtime.balanced_health import BalancedHealth


class BoundaryHealth(RailHealth):
    def __init__(self):
        super().__init__()
        self.boundaries = {}

    def add(self, kind, row):
        if kind == "transport":
            if row["event"] == "boundary_switch":
                self.boundaries[row["id"], row["rank"]] = row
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
            return [] if not self.frames else None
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
        if len(out) != 4 or len({(x["src"], x["dst"]) for x in out}) != 4:
            return None
        return sorted(out, key=lambda x: x["src"])

    def assess(self, view):
        result = super().assess(view)
        result.pop("sending_ranks", None)
        for item in result.get("repairs", []):
            for r in [item["src"], item["dst"]]:
                edge = item["connection"], r
                now = self.cursor[edge]
                if now["primary_bytes"] != self.boundaries[edge]["primary_bytes"]:
                    return dict(transport="unconfirmed", performance="insufficient")
        return result
