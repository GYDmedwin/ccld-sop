import subprocess
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tools.controller_fixture import compile_controller
from tools.prepare_metastack import ROOT
from adapters.coordination import Coordination
from adapters.metastack import MetaStack
from ccld_sop.capacity import Request, Quote, demand
from ccld_sop.policy import Action, Evidence, Resources, decide


@pytest.mark.parametrize("suite", ["q31", "q32", "q33", "q34", "q35"])
def test_controller(tmp_path, suite):
    exe = compile_controller(tmp_path, suite)
    subprocess.run([str(exe)], check=True)


def request():
    return Request("22", "run", 0, "abcdef1234567890", 43, 0, 1, ("v0001", "v0002"))


def manager(path):
    return SimpleNamespace(
        root=path,
        updated=43,
        manager=SimpleNamespace(job_name="22"),
        inbox=SimpleNamespace(binding={"epoch": 0, "attempt": "run"}),
        resources=Resources(
            ready=frozenset(["v0001"]), unavailable=frozenset(["v0002"])
        ),
    )


def test_local_first():
    e = Evidence(request().retained, 43, True, checkpoint=32)
    owned = Resources(frozenset((*e.hosts, "v0003")), spares=("v0003",))
    assert demand(decide(e, owned)) == (0, 0)
    failed = Resources(frozenset(["v0001", "v0003"]), frozenset(["v0002"]), ("v0003",))
    assert demand(decide(e, failed)) == (0, 0)
    without = replace(failed, spares=())
    assert demand(decide(e, without)) == (1, 1)
    assert demand(decide(e, without), True) == (0, 1)
    assert demand(decide(replace(e, checkpoint=None), without)) == (0, 0)


@pytest.mark.parametrize(
    "case", ["next_window", "next_epoch", "different_id", "timeout", "new_step"]
)
def test_late_quote(tmp_path, case):
    gate = Event()

    def blocking(req):
        assert gate.wait(2)
        if case == "timeout":
            raise TimeoutError
        if case == "different_id":
            req = replace(req, request_id="0000000000000000")
        return Quote(req, "v0003", 0.0)

    m = manager(tmp_path)
    port = Mock()
    port.quote.side_effect = blocking
    session = Coordination(m, port, "22", budget_ms=1000)
    report = dict(window=[9, 40], rates={})
    e = Evidence(request().retained, 43)
    try:
        assert session.ask(e, report) is None
        assert not session.pending[1].done()
        assert session.ask(e, report) is None
        if case == "next_epoch":
            m.inbox.binding["epoch"] = 1
        if case == "next_window":
            report["window"] = [25, 56]
        gate.set()
        from concurrent.futures import wait

        assert not wait([session.pending[1]], timeout=2).not_done
        offer = session.ask(replace(e, common_update=44), report)
        if case == "new_step":
            assert (
                offer["update"] == 44
                and offer["candidate"] is None
                and offer["ready_in_s"] == 0
            )
        else:
            assert offer is None
        assert not port.submit.called and not port.readback.called
    finally:
        gate.set()
        session.close()


def test_ask_and_loss_share_mailbox(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / ".build"))
    m = manager(tmp_path)
    port = Mock()
    gate = Event()

    def wait_for_quote(req):
        assert gate.wait(2)
        return Quote(req, None, None)

    port.quote.side_effect = wait_for_quote
    session = Coordination(m, port, "22", budget_ms=1000)
    try:
        e = Evidence(request().retained, 43)
        session.ask(e, dict(window=[9, 40], rates={}))
        fault = replace(e, interrupted=True, checkpoint=32)
        plan = decide(fault, m.resources)
        session.evaluate(fault, plan, None)
        assert not port.submit.called
        gate.set()
        session.pending[1].result(timeout=2)
        session.evaluate(fault, plan, None)
        session.evaluate(fault, plan, None)
        port.submit.assert_called_once()
        assert session.need.retained == ("v0001",)
        assert session.need.update == 32
        bad = dict(
            request=session.need.request_id,
            status="DELIVERED",
            new_host="v0003",
            allocation=["v0002", "v0003"],
        )
        for wrong in (bad, dict(bad, request="other"), dict(bad, status="OFFER")):
            port.readback.return_value = wrong
            with pytest.raises(ValueError):
                session.poll()
        m.inbox.binding["epoch"] = 1
        with pytest.raises(ValueError):
            session.poll()
        m.inbox.binding["epoch"] = 0
        port.readback.return_value = dict(
            request=session.need.request_id, status="NO_CAPACITY"
        )
        session.poll()
        assert session.activate_dp({}) is None
        assert session.hold["reason"] == "capacity_exhausted"
        assert session.hold["request"] == session.need.request_id
        assert not port.acknowledge.called
    finally:
        gate.set()
        session.close()


def test_native_channel():
    c = Mock(sent=None)
    c.verify.return_value = {"NodeList": "v[0001-0002]"}
    client = Mock(current_job_id="22")
    client.recovery_channel.return_value = c
    req = request()
    port = MetaStack(client, req.retained, req.attempt, req.epoch)
    c.s.run.return_value = f"QUOTE:{req.request_id}:v0003:625"
    assert port.quote(req) == Quote(req, "v0003", 0.625)
    assert c.verify.call_count == 2
    for response in (
        f"QUOTE:{req.request_id}:v0001:0",
        "QUOTE:other:v0003:0",
        f"OFFER:{req.request_id}:v0003",
    ):
        c.s.run.return_value = response
        with pytest.raises(ValueError):
            port.quote(req)
    with pytest.raises(ValueError):
        port.quote(replace(req, epoch=1))
    need = replace(req, minimum=1, retained=("v0001",))
    c.s.run.reset_mock()
    c.verify.return_value = {"NodeList": "v0001"}
    port.submit(need, 30000)
    port.submit(need, 30000)
    c.s.run.assert_called_once_with(
        "scontrol",
        "update",
        "JobId=22",
        f"Comment=SOP3:NEED:{req.request_id}:30000:v0001",
    )
    with pytest.raises(ValueError):
        port.quote(req)
