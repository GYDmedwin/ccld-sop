"""Exercise both CM policies on the same pre-decision prefix and checkpoint."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from adapters.metastack.shared import Shared
from adapters.sharing import Sharing
from ccld_sop.capacity import Quote, Request
from ccld_sop.opportunity import Work
from tools.replay_benefit import ingest, inspect, record_checkpoint, r, start
from experiments.one_side.boundary import BoundaryHealth


SOURCE = r.OUTPUT / "CCLD-MoveValue/runs/a448/result/node-0/auto1"
BASE = Work(89, 448, 0, 37089, 155332, 62834)
DUAL = replace(
    BASE, typical_fast_us=37035, typical_stay_us=155376, typical_pause_ms=42493
)


def test_wire_compatibility():
    slurm = Mock(current_job_id=7)
    req = Request("7", "trial", 0, "a" * 16, 89, 0, 1, ("v0001", "v0002"))
    port = Shared(slurm, req.retained, req.attempt, req.epoch)
    ch = port.channel
    ch.sent = None
    ch.verify.return_value = {"NodeList": "v[0001-0002]"}
    for invalid in (
        replace(DUAL, typical_fast_us=None),
        replace(DUAL, typical_pause_ms=63000),
        replace(DUAL, typical_stay_us=155331),
    ):
        with pytest.raises(ValueError, match="invalid typical"):
            port.move(req, "v0002", invalid, 30000)
    ch.s.run.assert_not_called()
    for work, op, extra in (
        (BASE, "MOVE", ""),
        (DUAL, "MOVE2", ":37035:155376:42493"),
    ):
        port.move(req, "v0002", work, 30000)
        ch.s.run.assert_called_with(
            "scontrol",
            "update",
            "JobId=7",
            f"Comment=SOP3:{op}:{req.request_id}:30000:89:448:0:37089:155332:62834"
            f"{extra}:v0002:v[0001-0002]",
        )


@pytest.mark.skipif(not SOURCE.is_dir(), reason="requires CCLD-MoveValue archive")
@pytest.mark.parametrize(
    "case", ["legacy", "grant", "shorter", "unowned", "changed_source", "zero_low"]
)
def test_replay_448(tmp_path, case):
    # Read only the pre-existing profile. No outcome or future training step is
    # used to construct the policy's prediction, grant, or handover decision.
    profile = r.read(SOURCE / "sealed.json")["profile"]
    m = start(SOURCE, tmp_path, scenario=True)
    m.ctx.sop_inbox._transport_health = BoundaryHealth()
    m.log_monitor.train_samples = (89 + 448) * 4
    ingest(m, SOURCE, -1, 89)
    record_checkpoint(m, 89)
    assert inspect(m)[0]["action"] == "CONTINUE"
    if case == "zero_low":
        profile["history"].append(
            dict(profile["history"][0], attempt="failed", after_tps=0)
        )
    port = Mock(devices_per_host=8)
    port.quote.side_effect = lambda req: Quote(req, "spare-X", 0)
    s = Sharing(
        m.ctx.sop_planner,
        port,
        "7",
        profile=profile,
        budget_ms=30000,
        dual=case != "legacy",
    )
    try:
        s.bind_checkpoint(Mock(), Mock())
        assert inspect(m)[0]["action"] == "CONTINUE"
        s.pending[1].result(timeout=2)
        plan, price = inspect(m)
        assert plan["action"] == "CONTINUE" and not s.approval
        if case == "zero_low":
            assert price["saved_s"] > 0 and price["conservative_saved_s"] is None
        else:
            assert price["saved_s"] == pytest.approx(10.524341493718872, abs=1e-9)
            assert price["conservative_saved_s"] == pytest.approx(
                -9.860031352340869, abs=1e-9
            )
        if case in ("legacy", "zero_low"):
            assert price["verdict"] == "no_robust_gain"
            port.move.assert_not_called()
            return
        assert price["verdict"] == "optional_gain"
        req = s.move
        assert req.minimum == 0 and req.target == 1
        port.move.assert_called_once_with(req, profile["bottleneck_host"], DUAL, 30000)
        port.status.return_value = "OFFER"
        port.readback.return_value = dict(
            request=req.request_id,
            status="DELIVERED",
            new_host="spare-X",
            allocation=[*req.retained, "spare-X"],
        )
        assert inspect(m)[0]["action"] == "CONTINUE" and s.grant and not s.approval
        if case == "shorter":
            m.log_monitor.train_samples = (89 + 320) * 4
        elif case == "unowned":
            m.slurm_mgr.assigned.remove("spare-X")
        elif case == "changed_source":
            profile["bottleneck_host"] = req.retained[0]
        port.release.return_value = {"NodeList": ",".join(req.retained)}
        plan, price = inspect(m)
        if case == "grant":
            assert plan["action"] == "REPLACE" and plan["request"] == req.request_id
            assert s.approval and plan["target"].count("spare-X") == 8
            assert price["verdict"] == "replace" and price["conservative_saved_s"] < 0
            port.release.assert_not_called()
        else:
            assert plan["action"] == "CONTINUE" and not s.approval
            assert (
                price["verdict"]
                == {
                    "shorter": "no_typical_gain",
                    "unowned": "no_usable_grant",
                    "changed_source": "no_offer",
                }[case]
            )
            port.release.assert_called_once_with(req, "spare-X", list(req.retained))
            port.cancel.assert_called_once_with(req)
        port.acknowledge.assert_not_called()
    finally:
        s.close()
