"""Run the private file bridge and both host-name adapters against the C handlers."""

from contextlib import closing
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from threading import Event, Thread
from unittest.mock import Mock

import pytest
from tools import replay_cm as r
from cluster_manager.node_management import slurm_manager
from ccld_sop.capacity import Request
from experiments.hybrid_grant import controller as bridge
from experiments.job_cycle.controller import controller
from tests.test_elastic_dispatch import run as shrink_job
from tests.test_elastic_return import reduced, review


@pytest.fixture
def connected(tmp_path, monkeypatch):
    init = dict(job="1", hosts=list(bridge.ACTIVE), attempt="run", epoch=0)
    site = r.Site(bridge.ACTIVE, bridge.ACTIVE)
    with controller(tmp_path, site, init) as (api, _):
        expand = Mock()
        expand.reserve.side_effect = lambda name, *args: (
            "1" if name == "hybrid" else api.reserve(name, *args)
        )

        def inspect(job):
            state, nodes = api.inspect(job)
            return dict(state, JobName="hybrid"), nodes

        expand.inspect.side_effect = inspect
        expand.run.side_effect = api.run
        expand.fields.side_effect = api.fields
        inventory = Mock()
        inventory.state.return_value = dict(State="ALLOCATED", GresUsed="gpu:8")
        nodes = Mock(HOSTS=["a", "b", "c"], ATTEMPT="run", SHARED=tmp_path)
        monkeypatch.setattr(slurm_manager, "SlurmMgr", Mock(return_value=site))
        for name, module in (
            ("inventory", inventory),
            ("expand", expand),
            ("nodes", nodes),
            ("controller", bridge),
        ):
            monkeypatch.setitem(sys.modules, name, module)
        spec = spec_from_file_location(
            "mapped", Path(bridge.__file__).with_name("decision.py")
        )
        mapped = module_from_spec(spec)
        spec.loader.exec_module(mapped)
        monkeypatch.setitem(sys.modules, "decision", mapped)
        mapped.LOG = tmp_path / "result"
        for key, value in dict(
            SOP_POLICY="unified",
            SOP_RESERVED="1",
            SOP_PROTECT="0",
            CLUSTER_SCHEDULE="SLURM",
        ).items():
            monkeypatch.setenv(key, value)
        for directory in ("result", "bridge"):
            (tmp_path / directory).mkdir()
        monkeypatch.setattr(
            bridge,
            "Path",
            Mock(
                side_effect=lambda p: tmp_path / str(p).lstrip("/"),
                cwd=lambda: tmp_path,
            ),
        )
        (tmp_path / "ctld.log").touch()
        client = bridge.Client("/bridge")
        worker = Thread(target=bridge._serve, daemon=True)
        worker.start()
        client.ready(3)
        try:
            client.bind("run")
            yield api, mapped.HostPort(client)
        finally:
            client.close()
            worker.join(timeout=3)
        assert not worker.is_alive()


def test_local_reconciliation_cannot_expand_the_allocation(connected):
    api, port = connected
    req = Request("1", "run", 0, "b" * 16, 24, 0, 1, ("a", "b"))
    assert port.reconcile(req, ["a", "b"])["NodeList"] == "v[0001-0002]"
    with pytest.raises(RuntimeError):
        port.reconcile(req, ["a", "c"])
    assert not api.events


def test_local_shrink_is_visible_before_new_group_quotes(connected, shrink_job):
    api, port = connected
    job, session, _ = shrink_job(port=port)
    with closing(session):
        assert api.exchange("read")["notifications"] == 0
        assert r.tick(job)[0]["action"] == "SHRINK"
    row = session.reports.last
    assert (row.action, row.epoch, row.common) == ("shrink", 0, 3)
    assert not session.reports.pending
    port.report_impact(row)  # Duplicate delivery is harmless.
    state = api.exchange("read")
    assert state["notifications"] == 1 and state["mailbox"] == "-"
    assert state["allocation"] == list(bridge.ACTIVE)
    assert "reduction in worker count" in state["notice"]
    for attempt, epoch in (("other", 1), ("run", 2)):
        with pytest.raises(RuntimeError, match="scope changed"):
            port.client.bind(attempt, epoch)
    assert port.client.bind("run", 1) == ("1", "run", 1)
    with pytest.raises(RuntimeError, match="foreign operation"):
        port.report_impact(row)
    with pytest.raises(RuntimeError, match="scope changed"):
        port.client.bind("run", 0)
    req = Request("1", "run", 1, "a" * 16, 5, 0, 1, ("a", "b"))
    current = type(port)(port.client)
    assert current.quote(req).request == req
    assert api.exchange("read")["notifications"] == 1


@pytest.mark.parametrize("saved", [False, True])
def test_delayed_reply_is_checked_once_on_new_evidence(connected, tmp_path, saved):
    from decision import StreamPort

    api, original = connected
    original.client.bind("run", 1)
    port = StreamPort(original.client)
    waiting, unblock = Event(), Event()

    def delay(reply):
        waiting.set()
        assert unblock.wait(8)

    port.delay_reply = delay
    api.exchange("peer SOP3:RISK:2222222222222222:0:0:none:v0004")
    with reduced(tmp_path, port) as s:
        try:
            review(s, 100)
            s.pending[1].result(timeout=3)
            review(s, 100)
            req = s.move
            assert req and not req.minimum
            assert port.lookup_delivery(req) is None
            with pytest.raises(RuntimeError, match="scope changed"):
                port.client.bind("run", 2)
            api.exchange("inspect")
            review(s, 101)
            assert waiting.wait(3)
            pending = s.receiving
            assert pending and not pending.done()
            with pytest.raises(RuntimeError, match="request changed"):
                port.lookup_delivery(replace(req, request_id="a" * 16))
            review(s, 102)
            assert not s.lookup and not s.grant
            if saved:
                s.planner.view.point = 120
            review(s, 120)
            assert s.lookup.result(timeout=3)["request"] == req.request_id
            assert not s.approval and not s.checkpoints.retire.called
            review(s, 120)
            if saved:
                assert s.approval["from_step"] == 120
                assert s.handover(s.approval)["first"] == 121
            else:
                assert not s.move and not s.checkpoints.retire.called
            assert not pending.done()
        finally:
            unblock.set()
        pending.result(timeout=3)
        s.poll()
        assert len([e for e in r.lines(s.log) if e["event"] == "move_delivery"]) == 1
    events = [e["command"] for e in api.events]
    assert events.count("merge") == 1 and api.ack_attempts == int(saved)
    assert events.count("return2") == int(saved)
    assert events.count("return3") == int(not saved)
    assert api.exchange("read")["notifications"] == int(saved)
    with pytest.raises(RuntimeError):
        port.lookup_delivery(req)
    api.exchange("reinspect2" if saved else "reinspect3")


@pytest.mark.parametrize("end", ["cancel", "return", "verified", "expired"])
def test_minimum_request_through_file_bridge(connected, end):
    api, port = connected
    req = Request("1", "run", 0, "a" * 16, 24, 1, 1, ("a",))
    with pytest.raises(RuntimeError, match="CM and controller differ"):
        port.submit(req, 30000)
    api.exchange("lost")
    with pytest.raises(RuntimeError, match="stale scope"):
        port.submit(replace(req, epoch=1), 30000)
    port.submit(req, 30000)
    assert port.readback() is None
    if end == "cancel":
        port.withdraw_need(req, None)
        assert api.exchange("read")["mailbox"].endswith(":why-cancelled")
    else:
        api.exchange("inspect")
        if end == "expired":
            api.exchange("expire")
        receipt = port.readback()
        assert receipt["request"] == req.request_id
        if end == "expired":
            assert receipt["status"] == "NO_CAPACITY"
            assert receipt["site_reason"] == "lease_expired"
            assert receipt["allocation"] == ["a"]
        else:
            assert receipt["allocation"] == ["a", "c"] and receipt["new_host"] == "c"
            if end == "return":
                port.withdraw_need(req, receipt)
                assert api.exchange("read")["notes"][2].startswith("SOP2/SUSPECT/")
                assert api.exchange("reinspect3")["notes"][2].startswith("SOP2/READY/")
            else:
                ack = port.acknowledge(
                    dict(
                        request=req.request_id,
                        mode="replace",
                        failed=1,
                        rank_to_host={"0": "a", "1": "c"},
                    )
                )
                assert ack == "VERIFIED:" + req.request_id + ":v0003"
    result = api.exchange("read")
    assert result["allocation"] == (
        ["v0001", "v0003"] if end == "verified" else ["v0001"]
    )
    assert not result["notifications"]
