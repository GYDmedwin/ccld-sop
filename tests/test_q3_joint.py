"""Cross-phase races and supervisor exits. No live scheduler."""

from types import SimpleNamespace
from unittest.mock import Mock, call
import errno
import json
import subprocess

import pytest
from tools.controller_fixture import compile_controller
from tools.prepare_metastack import ROOT
from adapters.standby import StandbyCoordination
from ccld_sop.policy import Action, Evidence, Resources, decide


@pytest.fixture(scope="module")
def controller(tmp_path_factory):
    return compile_controller(tmp_path_factory.mktemp("controller"), "q3_audit/closure")


@pytest.mark.parametrize(
    "case", ["normal", "move", "withdrawn", "mailbox", "hard", "unconfirmed"]
)
def test_combinations(controller, case):
    row = subprocess.check_output([controller, case], text=True).strip()
    data = dict(x.split("=", 1) for x in row.split())
    assert data["case"] == case
    if case == "mailbox":
        assert int(data["ask_rc"]) == errno.EBUSY and data["visible"].startswith(
            "YIELD:"
        )
    elif case == "unconfirmed":
        assert (
            data["granted"]
            == data["in_use"]
            == data["new_request_busy"]
            == data["open"]
            == "1"
        )
    elif case == "hard":
        assert data["actual"] == "2" and data["settled"] == "1"
    else:
        assert data["move_offer"] == data["move_admission"] == "0"
        assert (
            data["ordinary_release"]
            == data["owner_ledger"]
            == ("0" if case == "withdrawn" else "3")
        )


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / ".build"))
    from cluster_manager.runtime.recovery_policy import RecoveryPolicy

    binding = dict(
        job="20",
        attempt="run",
        epoch=0,
        committed=8,
        hosts=["i", "j", "k"],
        committed_state="saved",
        engine="ftccl_single_dp",
    )
    dp = RecoveryPolicy(binding)
    dp.phase = "WAITING_CAPACITY"
    dp.request = dict(failed=1, preserve=[0, 2], request="a" * 16, minimum=0)
    facts = Evidence(tuple(binding["hosts"]), 8, True, replay_from=8)
    p = SimpleNamespace(
        inbox=SimpleNamespace(binding={"epoch": 0, "attempt": "run"}),
        dp=dp,
        resources=Resources(frozenset(["i", "k"]), frozenset(["j"])),
        root=tmp_path,
        updated=8,
    )
    port = Mock(scope=("20", "run", 0))
    port.reconcile.return_value = {"JobState": "RUNNING", "JobId": "20"}
    session = StandbyCoordination(p, port=port, budget_ms=8000)
    try:
        yield session, p, facts
    finally:
        session.close()


def test_shrink_rechecks_survivors(client):
    session, p, x = client
    plan = session.evaluate(x, decide(x, p.resources), None)
    assert plan.action == Action.SHRINK
    session.port.submit.assert_not_called()
    session.port.reconcile.side_effect = ValueError("stale allocation")
    with pytest.raises(ValueError, match="stale allocation"):
        session.activate_dp(vars(plan))
    assert p.dp.phase == "WAITING_CAPACITY" and not (p.root / "plan.json").exists()


def test_no_capacity_holds_once(client):
    session, p, x = client
    p.dp.request["minimum"] = 1
    plan = decide(x, p.resources)
    session.evaluate(x, plan, None)
    session.port.readback.return_value = dict(
        status="NO_CAPACITY", request="a" * 16, allocation=["i", "k"]
    )
    session.port.reconcile.side_effect = TimeoutError
    for _ in range(2):
        session.poll()
        blocked = session.evaluate(x, plan, None)
        assert blocked.reason == "capacity_exhausted" and not session.activate_dp(
            vars(blocked)
        )
    session.port.submit.assert_called_once()
    session.port.readback.assert_called_once()
    ticket = json.loads((p.root / "hold.json").read_text())
    assert ticket["committed"] == 8 and ticket["native"] == {"unknown": "TimeoutError"}
    assert (
        p.dp.phase == "HOLD"
        and len(
            [
                s
                for s in session.log.read_text().splitlines()
                if json.loads(s)["event"] == "escalated"
            ]
        )
        == 1
    )


def test_no_first_commit_retains_native_allocation(client):
    session, p, x = client
    p.dp.request["minimum"] = 1
    session.evaluate(x, decide(x, p.resources), None)
    session.port.readback.return_value = dict(
        kind="delivery",
        status="DELIVERED",
        request="a" * 16,
        allocation=["i", "k", "n"],
        new_host="n",
    )
    session.poll()
    p.resources = Resources(frozenset(["i", "k", "n"]), frozenset(["j"]), ("n",))
    act = session.activate_dp(vars(decide(x, p.resources)))
    assert act["mode"] == "replace"
    session.run_dp(act, Mock(side_effect=TimeoutError))
    assert (
        session.hold["reason"] == "unconfirmed_first_commit"
        and session.hold["request"] == act["request"]
    )
    # Recheck the grant before issuing the plan and record ownership on timeout.
    assert (
        session.port.reconcile.call_args_list
        == [call(session.need, ["i", "k", "n"])] * 2
    )
    late = Mock()
    with pytest.raises(ValueError, match="no authorized activation"):
        session.run_dp(act, late)
    late.assert_not_called()
    for method in ("release", "cancel", "acknowledge"):
        getattr(session.port, method).assert_not_called()
    assert not session.activate_dp(vars(decide(x, p.resources)))


@pytest.mark.parametrize("failure", ["ownership", "publish"])
def test_no_actuation_after_grant_or_publication_failure(client, failure):
    session, p, x = client
    p.dp.request["minimum"] = 1
    session.evaluate(x, decide(x, p.resources), None)
    session.port.readback.return_value = dict(
        kind="delivery",
        status="DELIVERED",
        request=session.need.request_id,
        allocation=["i", "k", "n"],
        new_host="n",
    )
    session.poll()
    p.resources = Resources(frozenset(["i", "k", "n"]), frozenset(["j"]), ("n",))
    act = session.activate_dp(vars(decide(x, p.resources)))
    if failure == "ownership":
        session.port.reconcile.side_effect = ValueError("allocation changed")
    else:
        (p.root / "plan.json").mkdir()
    read = Mock()
    with pytest.raises((ValueError, OSError)):
        session.run_dp(act, read)
    assert not (p.root / "plan.json").is_file()
    assert session.hold["reason"] == "dp_dispatch_unconfirmed"
    read.assert_not_called()
    session.port.acknowledge.assert_not_called()
    session.port.release.assert_not_called()
