"""Replay one optional move at the call to Sharing.handover.

Use archived CM evidence and real Sharing checks. The extra invocations and
the invalid proof are synthetic. Count calls to a mocked executor and port.
Approval validation and exclusive claiming are both in the actual CM adapter.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from tools import replay_cm as cm
from adapters.sharing import Sharing
from ccld_sop.capacity import Request
from ccld_sop.policy import Action, Evidence, Plan


TRACE = "CCLD-Q3-Joint/result/live/w2/a"


def _trial(root, plan, events, budget_ms, case):
    move = events["move"]
    fields = dict(move["request"])
    fields["retained"] = tuple(fields["retained"])
    req = Request(**fields)
    delivery, approval = events["move_delivery"], events["approved"]
    binding = dict(attempt=req.attempt, epoch=req.epoch)
    planner = SimpleNamespace(
        root=root,
        inbox=SimpleNamespace(binding=binding),
        manager=SimpleNamespace(job_name=req.job_id),
        updated=delivery["common"],
    )
    port = Mock()
    port.status.return_value = "OFFER"
    port.readback.return_value = delivery["receipt"]
    port.acknowledge.return_value = events["verified"]["reply"]
    port.release.return_value = events["release"]["kept"]
    port.reconcile.return_value = delivery["receipt"]["job_receipt"]
    session = Sharing(
        planner,
        port,
        req.job_id,
        profile={"bottleneck_host": move["source"]},
        budget_ms=budget_ms,
    )
    try:
        # Begin with the recorded queued request. Exercise actual readback
        # validation and post-delivery approval before varying caller behavior.
        session.move, session.source = req, move["source"]
        session.poll()
        session.evaluate(
            Evidence(req.retained, planner.updated),
            Plan(Action.CONTINUE, "progress_confirmed", req.retained),
            {"verdict": "optional_gain"},
        )
        assert session.grant == delivery["receipt"]
        planner.updated = approval["common"]
        session.evaluate(
            Evidence(req.retained, planner.updated),
            Plan(
                Action.REPLACE,
                plan["reason"],
                tuple(plan["target"]),
                plan["scope"],
                plan["from_step"],
            ),
            approval["benefit"],
        )
        assert cm.lines(session.log)[-1]["event"] == "approved"
        assert approval["request"] == session.grant["request"] == req.request_id
        # Old plans predate publication of the request in the plan itself.
        # Recover that one field from this run's independently matched approval.
        plan = dict(plan, request=approval["request"])
        proofs = events["resumed"]["proofs"]
        restart = Mock(return_value=proofs)
        blocked = []

        def invoke():
            try:
                session.handover(plan, restart)
            except ValueError as error:
                if str(error) not in (
                    "handover already claimed",
                    "unauthorized handover",
                    "handover on hold",
                ):
                    raise
                blocked.append(str(error))

        if case == "stale_epoch":
            binding["epoch"] += 1
        elif case == "wrong_request":
            plan["request"] = "0000000000000000"
        elif case == "wrong_checkpoint":
            plan["from_step"] += 1
        elif case == "after_hold":
            # Perturb one worker's state, then present a valid-looking retry.
            restart.return_value = [dict(proofs[0], state="conflict"), *proofs[1:]]
            try:
                invoke()
            except ValueError:
                assert session.hold["reason"] == "invalid_first_commit"
            else:
                raise AssertionError("inconsistent update accepted")
            assert not port.acknowledge.called and not port.release.called
            restart.return_value = proofs
        elif case == "after_success":
            invoke()
            assert (
                restart.call_count
                == port.acknowledge.call_count
                == port.release.call_count
                == 1
            )
        invoke()
        assert all(
            call.args == (events["activate"]["plan"],)
            for call in restart.call_args_list
        )
        return dict(
            restart=restart.call_count,
            ack=port.acknowledge.call_count,
            release=port.release.call_count,
            hold=session.hold["reason"] if session.hold else None,
            blocked=blocked,
        )
    finally:
        session.close()


def run():
    folder = cm.OUTPUT / TRACE
    plan = cm.read(folder / "cm-plan.json")
    budget_ms = cm.read(folder / "allocation.json")["budget_ms"]
    rows = cm.lines(folder / "capacity.jsonl")
    events = {}
    for name in (
        "move",
        "move_delivery",
        "approved",
        "activate",
        "resumed",
        "verified",
        "release",
    ):
        (events[name],) = [x for x in rows if x["event"] == name]
    assert plan == cm.read(folder / "cm-status.json")["decision"]
    assert plan["from_step"] == events["activate"]["plan"]["checkpoint"]
    cases = {}
    invalid = ("stale_epoch", "wrong_request", "wrong_checkpoint")
    for case in ("normal", *invalid, "after_hold", "after_success"):
        with TemporaryDirectory() as tmp:
            result = cases[case] = _trial(Path(tmp), plan, events, budget_ms, case)
        assert result["restart"] == int(case not in invalid)
        assert (
            result["ack"]
            == result["release"]
            == int(case in ("normal", "after_success"))
        )
        assert bool(result["blocked"]) == (case != "normal")
    return dict(trace=TRACE, cases=cases)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
