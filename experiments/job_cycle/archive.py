"""Drive recorded inbox batches through the current upward interfaces.
The endpoint is the controller fixture. No actuator, user or cluster is contacted.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import subprocess

from tools import replay_cm as r
from tools.controller_fixture import compile_controller
from tests.test_impact import Controller
from experiments.runtime_job import replay
from adapters.coordination import Coordination

NAMES = ("control-dp3", "slow-dp5", "hang-tp5", "crash-pp2")


def recorded(name, binary):
    original = replay.manager
    decisions = []
    with subprocess.Popen(
        [binary, "impacts"], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as child:
        site = Controller(child)
        session = None

        def bind(*args, **kwargs):
            nonlocal session
            job = original(*args, **kwargs)
            planner = job.ctx.sop_planner
            session = Coordination(planner, site.bind(planner), "1", budget_ms=500)
            return job

        try:
            with patch.object(replay, "manager", bind):
                for i, frame in enumerate(
                    replay.play(r.OUTPUT / "CCLD-RuntimeHardware/result" / name)
                ):
                    # Date the fixture reply before the transient job directory
                    # is removed. This is a replay, never a timing measurement.
                    stream = session.assistance
                    if stream.future:
                        stream.future.result(5)
                    if not decisions or decisions[-1]["decision"] != frame["decision"]:
                        decisions.append(
                            dict(
                                batch=i,
                                decision=frame["decision"],
                                common=frame["common_update"],
                            )
                        )
            assert (
                not session.need
                and not session.reports.revision
                and not session.assistance.pending
            )
        finally:
            if session:
                session.close()
            child.stdin.close()
        assert child.wait(timeout=5) == 0
        tickets = set()
        changes = []
        for row in site.receipts:
            assert row.rc == row.queue == row.count == 0 and row.mail == "-"
            assert row.row.startswith("SOP3:HELP:")
            fields = row.row[10:].split("/")
            tickets.add(fields[4])
            changes.append(
                dict(revision=int(fields[2]), state=fields[5], reason=fields[6])
            )
        if name == "crash-pp2":
            assert len(tickets) == 1 and [x["reason"] for x in changes] == [
                "no_recovery_point",
                "observation_gap",
            ]
        else:
            assert not tickets
        return dict(
            archive=name,
            decisions=decisions,
            tickets=len(tickets),
            changes=changes,
            operations=0,
            notifications=0,
        )


def verify():
    with TemporaryDirectory() as root:
        binary = compile_controller(Path(root), "../tests/operations")
        return [recorded(name, binary) for name in NAMES]
