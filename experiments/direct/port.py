"""Single-epoch MOVE2 client for the isolated FrontEnd. No training policy."""

import re
import time

import expand as e
import inventory


_FIELDS = (
    "update",
    "remaining",
    "replay",
    "fast_us",
    "stay_us",
    "pause_ms",
    "typical_fast_us",
    "typical_stay_us",
    "typical_pause_ms",
)


class Port:
    def __init__(self, job: str, hosts: list[str]):
        e.isolate()
        e.check(
            job.isdecimal()
            and hosts
            and len(set(hosts)) == len(hosts)
            and all(re.fullmatch(r"v[0-9]{4}", h) for h in hosts),
            "invalid allocation",
        )
        self.job, self.hosts = job, sorted(hosts)
        self.ticket = self.source = self.claiming = self.verified = None
        state, members = e.inspect(job)
        self.start = state["StartTime"]
        e.check(
            members == self.hosts
            and state["JobState"] == "RUNNING"
            and state["Restarts"] == "0",
            "foreign allocation",
        )
        e.gpu = True

    def _verify(self, hosts):
        state, nodes = e.inspect(self.job)
        e.check(
            nodes == sorted(hosts)
            and state["JobState"] == "RUNNING"
            and state["StartTime"] == self.start
            and state["Restarts"] == "0",
            "allocation changed",
        )
        return state

    def _update(self, comment):
        e.run("scontrol", "update", "JobId=" + self.job, "Comment=" + comment)

    def _reply(self, ticket):
        e.check(ticket and ticket == self.ticket, "stale request")
        words = e.run("squeue", "-h", "-j", self.job, "-o", "%k").split(":")
        e.check(len(words) == 3 and words[1] == ticket, "unexpected controller reply")
        return words

    def send(self, ticket, source, work):
        e.check(
            re.fullmatch("[0-9a-f]{16}", ticket)
            and self.ticket in (None, ticket)
            and self.source in (None, source)
            and source in self.hosts
            and self.claiming is None,
            "invalid MOVE2",
        )
        data = [work[k] for k in _FIELDS]
        e.check(all(type(x) is int and x >= 0 for x in data), "invalid price")
        membership = self._verify(self.hosts)["NodeList"]
        self._update(
            ":".join(
                ["SOP3", "MOVE2", ticket, "30000", *map(str, data), source, membership]
            )
        )
        self.ticket, self.source = ticket, source

    def status(self, ticket):
        stage = self._reply(ticket)[0]
        e.check(stage in ("QUEUED", "OFFER", "NO_CAPACITY"), "not a pending move")
        return stage

    def cancel(self, ticket):
        e.check(
            self.claiming is None and ticket and ticket == self.ticket,
            "cannot cancel this move",
        )
        self._update("SOP3:CANCEL:" + ticket)
        e.check(self.status(ticket) == "NO_CAPACITY", "withdrawal unconfirmed")
        self.ticket = self.source = None

    def claim(self, ticket):
        stage, _, node = self._reply(ticket)
        e.check(
            stage == "OFFER"
            and self.claiming is None
            and re.fullmatch(r"v[0-9]{4}", node)
            and node not in self.hosts,
            "no matching offer",
        )
        self._verify(self.hosts)
        # Do not retry a donor allocation after an uncertain merge.
        self.claiming = node
        donor = e.reserve("claim-" + ticket, node, 1, self.job)
        tmp, nodes = e.inspect(donor)
        e.check(nodes == [node] and tmp["JobState"] == "RUNNING", "wrong donor")
        e.run("scontrol", "update", "JobId=" + donor, "NumNodes=0")
        expected = sorted([*self.hosts, node])
        limit = time.monotonic() + 10
        while True:
            state = self._verify(expected)
            rows = e.run("scontrol", "-d", "-o", "show", "node", ",".join(expected))
            info = {r["NodeName"]: r for r in map(e.fields, rows.splitlines())}
            states = {h: x["State"] for h, x in info.items()}
            gres = {h: x["GresUsed"].split("(")[0] for h, x in info.items()}
            e.check(
                sorted(info) == expected
                and set(gres.values()) == {"gpu:8"}
                and set(states.values()) <= {"ALLOCATED", "ALLOCATED+COMPLETING"},
                "ineligible placement",
            )
            if (
                set(states.values()) == {"ALLOCATED"}
                and info[node].get("Comment") == "SOP2/IN_USE/" + self.job
                and self._reply(ticket) == ["DELIVERED", ticket, node]
            ):
                return dict(
                    kind="delivery",
                    status="DELIVERED",
                    request=ticket,
                    new_host=node,
                    donor=donor,
                    allocation=expected,
                    job_receipt=state,
                    node_states=states,
                    gres=gres,
                )
            e.check(time.monotonic() < limit, "delivery unconfirmed")
            time.sleep(0.075)

    def ack(self, ticket, new_host):
        e.check(
            ticket and ticket == self.ticket and new_host == self.claiming and new_host,
            "no matching delivery",
        )
        self._verify([*self.hosts, new_host])
        self._update("ACK2:" + ticket)
        reply = self._reply(ticket)
        record = inventory.state(new_host)
        e.check(
            reply == ["VERIFIED", ticket, new_host]
            and record["State"] == "ALLOCATED"
            and record.get("Comment") == "SOP2/VERIFIED/" + self.job,
            "commit unconfirmed",
        )
        self.verified = new_host
        return ":".join(reply)

    def release(self, source, keep):
        e.check(
            self.verified
            and source == self.source
            and source not in keep
            and sorted([*keep, source]) == sorted([*self.hosts, self.verified]),
            "invalid return",
        )
        self._verify([*keep, source])
        e.check(
            inventory.state(source).get("Comment") == "SOP2/IN_USE/" + self.job,
            "return not authorized",
        )
        e.run("scontrol", "update", "JobId=" + self.job, "NodeList=" + ",".join(keep))
        return self._verify(keep)
