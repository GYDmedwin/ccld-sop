"""Owner-side races not forced in the training workloads."""

from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from adapters.standby import Owner
from adapters.metastack.standby import Standby
from tools.prepare_metastack import ROOT

REPORT = dict(attempt="x", size=3, batch=6, micro=2)


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / ".build"))
    port = Mock(scope=("2", "x", 0), version="2" * 16, spare="extra")
    port.register.return_value = {}
    port.proposal.return_value = "3"
    pool = Mock(active=["i", "j", "k"], pool_lock=RLock())
    pool.normal_nodes.return_value = pool.active
    pool.backup_nodes.return_value = ["extra"]
    return port, pool


def owner(setup, allow=True):
    return Owner(*setup, REPORT, allow, Mock())


def test_risk_registration_and_stale_report(setup):
    port, pool = setup
    with pytest.raises(ValueError):
        Owner(port, pool, dict(REPORT, attempt="old"), True, Mock())
    port.register.assert_not_called()
    cm = owner(setup, False)
    port.register.assert_called_once_with(pool.active, 1, False)
    cm.poll(lambda: False)
    port.proposal.assert_not_called()
    cm.take("q", "extra")
    port.use_local.assert_called_once_with("q", "extra")
    with pytest.raises(ValueError):
        cm.take("q", "extra")


def test_interrupt_between_proposal_and_freeze(setup):
    port, _ = setup
    cm = owner(setup)
    cm.poll(iter([False, True]).__next__)
    port.give.assert_not_called()
    cm.take("r", "extra")
    cm.poll(lambda: False)
    port.give.assert_not_called()


def test_lending_consumes_right_exactly_once(setup):
    port, _ = setup
    cm = owner(setup)
    port.give.return_value = {"NumNodes": "3"}
    cm.poll(lambda: False)
    cm.poll(lambda: False)
    port.give.assert_called_once_with("3")
    with pytest.raises(ValueError):
        cm.take("r", "extra")
    port.use_local.assert_not_called()


def test_only_explicit_retain_unlocks(setup):
    port, _ = setup
    cm = owner(setup)
    port.give.return_value = None
    cm.poll(lambda: False)
    assert not cm.frozen
    port.give.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        cm.poll(lambda: False)
    with pytest.raises(ValueError):
        cm.take("r", "extra")


def test_native_rechecks_before_release_or_local_activation():
    slurm = Mock(current_job_id="2")
    p = Standby(slurm, ["i", "j", "k", "extra"], "x", 0)
    ch = p.channel
    ch.job = "2"
    ch.initial = ["i", "j", "k", "extra"]
    ch.sent = None
    p.spare = "extra"
    p.active = ["i", "j", "k"]
    p.version = "a" * 16
    ch.verify.return_value = {"NodeList": "extra,i,j,k"}
    ch.s.fields.return_value = dict(
        NodeName="extra", State="ALLOCATED", GresUsed="gpu:8", Comment="SOP2/IN_USE/9"
    )
    req = SimpleNamespace(job_id="2", attempt="x", epoch=0, retained=["i", "j"])
    with pytest.raises(ValueError):
        p.use_local(req, "extra")
    with pytest.raises(ValueError):
        p.give("3")
    ch.s.fields.return_value["Comment"] = "SOP2/IN_USE/2"
    ch.s.run.return_value = f"CONSENT:{p.version}:extra:5"
    with pytest.raises(ValueError):
        p.give("3")
    assert not any(
        arg.startswith("NodeList=")
        for call in ch.s.run.call_args_list
        for arg in call.args
    )


@pytest.mark.parametrize(
    "online,rigid,notify",
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_active_standby_receipt_uses_same_request(monkeypatch, online, rigid, notify):
    if online:
        monkeypatch.setenv("SOP_WINDOW_MS", "65000")
    else:
        monkeypatch.delenv("SOP_WINDOW_MS", raising=False)
    p = Standby(Mock(current_job_id="2"), ["i", "j", "k", "extra"], "x", 0)
    p.channel.initial = ["i", "j", "k", "extra"]
    p.channel.sent = None
    p.channel.verify.return_value = {"NodeList": "extra,i,j,k"}
    p._write = Mock()
    p._reply = Mock()
    p._check_spare = Mock()
    p.register(["i", "j", "k"], rigid, True)
    p.channel.verify.return_value = {"NodeList": "extra,i,k"}
    p._write.reset_mock()
    request = SimpleNamespace(
        job_id="2", attempt="x", epoch=0, request_id="c" * 16, retained=["i", "k"]
    )
    p._check_spare.side_effect = ValueError("not usable")
    with pytest.raises(ValueError):
        p.use_local(request, "extra")
    p._write.assert_not_called()
    p._check_spare.side_effect = None
    delivery = p.use_local(request, "extra")
    assert delivery["request"] == request.request_id == p.local
    if notify:
        p._write.assert_called_once_with(
            f"SOP3:TAKE:{p.version}:{request.request_id}:extra,i,k"
        )
    else:
        p._write.assert_not_called()
