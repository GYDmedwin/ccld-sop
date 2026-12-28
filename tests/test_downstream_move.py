"""Replay paired training receipts with a stub scheduler and launcher."""

from unittest.mock import Mock

import pytest

from adapters.sharing import Sharing
from ccld_sop.capacity import Quote
from experiments.dual.package import ARCHIVE, evidence
from tools.replay_benefit import inspect, r, record_checkpoint
from experiments.one_side.boundary import BoundaryHealth
from tests.test_cm import feed


@pytest.mark.skipif(not ARCHIVE.is_dir(), reason="requires CCLD-MoveValue archive")
@pytest.mark.parametrize("case", ["resume", "missing_rank", "shorter"])
def test_448_managed_move(tmp_path, monkeypatch, case):
    monkeypatch.chdir(tmp_path)
    evidence(tmp_path)  # Only the original prefix is visible to the running job.
    before, after = tmp_path / "before", tmp_path / "after"
    hosts, spare = ["v0001", "v0002"], "v0005"
    site = r.Site(hosts, hosts, [*hosts, spare])
    m = r.manager(before, site)
    p = m.ctx.sop_planner
    p.inbox._transport_health = BoundaryHealth()
    m.log_monitor.train_samples = (89 + 448) * 4
    record_checkpoint(m, 89)
    plan, _ = inspect(m)
    assert plan["action"] == "CONTINUE" and plan["transport"] == "frames_repaired"
    reroute = p.reports.last
    assert reroute.action == "reroute" and reroute.result == "resumed"
    repairs = p.last_health["repairs"]
    (source,) = {p.view.instances[e["fault_rank"]]["host"] for e in repairs}
    (rail,) = {e["primary"] for e in repairs}
    profile = dict(
        profile=f"rail{rail}",
        bottleneck_host=source,
        history=r.read(tmp_path / "history.json"),
    )
    port = Mock(devices_per_host=8)
    port.quote.side_effect = lambda req: Quote(req, spare, 0)
    port.acknowledge.return_value = "VERIFIED"
    port.release.return_value = {"JobId": "7"}
    s = Sharing(p, port, "7", profile=profile, dual=True, budget_ms=30000)
    calls = []

    def retire(command):
        calls.append("retire")
        assert command["request"] == s.grant["request"] and command["checkpoint"] == 89
        return [v["instance"] for v in p.view.instances.values()]

    def launch(command):
        assert calls == ["retire"] and command["epoch"] == 1
        calls.append("launch")
        for path in (after / "events").glob("*.jsonl"):
            row = r.read(path)
            r.put(path, dict(row, host=command["hosts"][row["rank"]]))
        if case == "missing_rank":
            next((after / "steps").glob("*.jsonl")).write_text("")
        new = r.manager(after, site)
        feed(
            new,
            r.EventType.LOG_MONITOR,
            type="checkpoint_loaded",
            iteration=89,
            path=command["checkpoint_dir"],
        )
        r.tick(new)
        digests = {
            int(k): tuple(v) for k, v in r.read(tmp_path / "digests.json").items()
        }
        return command["request"], new.ctx.sop_inbox, digests

    try:
        s.bind_checkpoint(retire, launch)
        s.enable_execution()
        assert inspect(m)[0]["action"] == "CONTINUE"
        s.pending[1].result(timeout=2)
        assert inspect(m)[1]["verdict"] == "optional_gain"
        req = s.move
        assert req.minimum == 0 and not calls
        site.assigned.append(spare)
        port.status.return_value = "OFFER"
        port.readback.return_value = dict(
            request=req.request_id,
            status="DELIVERED",
            new_host=spare,
            allocation=site.assigned,
        )
        assert inspect(m)[0]["action"] == "CONTINUE" and s.grant and not calls
        assert p.reports.last == reroute
        port.acknowledge.assert_not_called()
        if case == "shorter":
            m.log_monitor.train_samples = (89 + 320) * 4
            plan, price = inspect(m)
            assert (
                plan["action"] == "CONTINUE" and price["verdict"] == "no_typical_gain"
            )
            assert not calls and not s.proof
            assert p.reports.last == reroute
            port.acknowledge.assert_not_called()
            port.release.assert_called_once_with(req, spare, hosts)
        elif case == "missing_rank":
            with pytest.raises(ValueError, match="unverified restart"):
                inspect(m)
            assert r.tick(m)[1] == "NONE"
            assert s.hold and not s.proof and calls == ["retire", "launch"]
            assert p.reports.last.action == "replace"
            assert p.reports.last.result == "unconfirmed"
            port.acknowledge.assert_not_called()
            port.release.assert_not_called()
        else:
            plan, _ = inspect(m)
            assert plan["mode"] == "managed" and r.tick(m)[1] == "NONE"
            assert plan["action"] == "REPLACE" and calls == ["retire", "launch"]
            assert s.proof["loaded"] == 89 and s.proof["first"] == 90
            assert p.reports.last.action == "replace" and p.reports.last.common == 90
            assert p.reports.last.operation == req.request_id
            assert s.proof["digests_checked"] and len(s.proof["instances"]) == 16
            assert (
                s.proof["request"] == req.request_id
                and s.proof["hosts"].count(spare) == 8
            )
            assert [c[0] for c in port.method_calls][-2:] == ["acknowledge", "release"]
            assert port.release.call_args.args[:2] == (req, source)
    finally:
        s.close()
