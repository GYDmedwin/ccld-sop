"""Owner review and movement share only a source, never a mailbox or a health verdict."""

from functools import partial
from types import SimpleNamespace
import json

import pytest
from adapters.metastack.health import notify_inbox, review_return
from ccld_sop.capacity import Request
from ccld_sop.opportunity import Work
from experiments.job_cycle.controller import controller
from tools.replay_cm import Site

HOSTS = ["v0001", "v0002"]
SOURCE = HOSTS[1]
HINT = dict(kind="port_down", device="sim_rdma0:1", observed_ns=123)
TICKET = "b" * 16


class Inspector:
    def __init__(self, api):
        self.api = api
        self.reason = None

    def isolate(self):
        self.api.isolate()

    def fields(self, line):
        node = self.api.fields(line)
        if self.reason:
            node.update(State=node["State"] + "+DRAIN", Reason=self.reason)
        return node

    def run(self, *args):
        if "State=DRAIN" in args:
            assert not self.reason and args[-1].startswith("Reason=sop-")
            self.api.exchange("drain2")
            self.reason = args[-1][7:]
            return ""
        return self.api.run(*args)


@pytest.mark.parametrize("order", ["before", "queued", "delivered"])
def test_source_can_exit_while_under_review(tmp_path, order):
    init = dict(job="1", attempt="trial", epoch=0, hosts=HOSTS)
    req = Request("1", "trial", 0, "a" * 16, 89, 0, 1, tuple(HOSTS))
    sample = Work(89, 448, 0, 37089, 155332, 62834, 37035, 155376, 42493)
    with controller(tmp_path, Site(HOSTS, HOSTS), init, protect=0) as (api, port):
        site = Inspector(api)
        send = partial(notify_inbox, tmp_path / "operator")
        n = Site([], [])

        def review():
            members = api.exchange("read")["allocation"]
            for _ in range(2):
                assert port.refer(SOURCE, members, TICKET, HINT) == "CHECKING"
            assert review_return(site, n, SOURCE, send) == "busy" and not n.probes
            return api.exchange("read")["notes"][1].split("/")[2]

        if order == "before":
            old = review()
        port.move(req, SOURCE, sample, 60000)
        if order == "queued":
            old = review()
            updated = Work(90, 447, 1, 37089, 155332, 62834, 37035, 155376, 42493)
            port.move(req, SOURCE, updated, 60000)
        api.exchange("inspect")
        assert port.status(req) == "OFFER"
        assert port.readback()["new_host"] == "v0003"
        if order == "delivered":
            old = review()
        with pytest.raises(RuntimeError):
            api.exchange("node2 SOP2:RESULT:" + old + ":PASS")
        plan = dict(
            request=req.request_id, mode="move", failed=1, rank_to_host={"1": "v0003"}
        )
        assert port.acknowledge(plan).startswith("VERIFIED:")
        port.release(req, SOURCE, ["v0001", "v0003"])
        assert port.disposition(SOURCE, TICKET) == "SUSPECT"
        if order == "delivered":
            api.exchange("drain2")
            site.reason = "admin"

        def unavailable(_):
            raise TimeoutError("no probe result")

        for probe in (n, SimpleNamespace(run_nhc=unavailable)):
            assert review_return(site, probe, SOURCE, send) == "unknown"
        assert len(list((tmp_path / "operator").glob("*.json"))) == 1
        assert site.reason == ("admin" if order == "delivered" else None)
        for message in ("node2 SOP2:RESULT:" + old + ":PASS", "reuse2"):
            with pytest.raises(RuntimeError):
                api.exchange(message)
        n.failed.add(SOURCE)
        for _ in range(2):
            assert review_return(site, n, SOURCE, send) == "QUARANTINED"
        files = list((tmp_path / "operator").glob("*.json"))
        assert len(files) == 2 and all(
            json.loads(f.read_text())["finding"] == HINT for f in files
        )
        assert site.reason == ("admin" if order == "delivered" else "sop-" + TICKET)
        assert api.exchange("read")["allocation"] == ["v0001", "v0003"]
        n.failed.clear()
        n.passed.add(SOURCE)
        n.check_device = lambda host,kind,dev: (host,kind,dev)==(SOURCE,HINT["kind"],HINT["device"])
        assert review_return(site, n, SOURCE, send, repaired=True) == "NORMAL"
        assert review_return(site, n, SOURCE, send) is None
        with pytest.raises(RuntimeError):
            api.exchange("reuse2")
        api.exchange("undrain2")
        api.exchange("reuse2")
        assert port.disposition(SOURCE, TICKET) == "NORMAL"


def test_failed_native_drain_does_not_silence_operations(tmp_path):
    from unittest.mock import Mock

    row = dict(
        NodeName=SOURCE,
        State="IDLE",
        GresUsed="gpu:0",
        Comment="SOP2/QUARANTINED/0/" + TICKET,
    )

    def run(*args):
        if "State=DRAIN" in args:
            raise RuntimeError("unavailable")
        return dict(row)

    site = SimpleNamespace(run=run, fields=dict, isolate=lambda: None)
    send = Mock()
    with pytest.raises(RuntimeError, match="native drain not confirmed"):
        review_return(site, None, SOURCE, send)
    send.assert_called_once()
    assert send.call_args.args[0]["action"] == "check_isolation"
    assert not send.call_args.args[0]["drained"]
