"""Validate the TCP repair only. Use the existing CM rail throughput observer."""

from cluster_manager.runtime.rail_health import RailHealth


class TCPHealth(RailHealth):
    def __init__(self):
        super().__init__()
        self.switch = {}

    def add(self, kind, row):
        if kind == "transport":
            if self.switch.setdefault(row["rank"], row) != row:
                self.invalid = True
            return
        super().add(kind, row)

    def repairs(self, view, pairs):
        if not self.switch:
            return []
        if set(self.switch) != {0, 1} or pairs != [(0, 1)]:
            return None
        a, b = self.switch[0], self.switch[1]
        if (
            (a["event"], b["event"]) != ("peer_eof", "reconnected")
            or a["digest"] != b["digest"]
            or a["seq"] != b["seq"]
        ):
            return None
        for r, x in self.switch.items():
            row = self.ops[r].get(("tcp", x["seq"]))
            if (
                x["worker_pid"] != view.instances[r]["pid"]
                or x["peer"] != 1 - r
                or x["lane"] != 1
                or not row
                or row["lane"] != 1
            ):
                return None
        return [
            dict(
                # Use the same pair identity as the validated collective.
                connection="tcp",
                sequence=a["seq"],
                src=0,
                dst=1,
                dp=[0, 1],
                ack=a["mono"],
                delivered=b["mono"],
                method="tcp_eof",
            )
        ]
