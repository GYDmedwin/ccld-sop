"""Local review probes. Report observations, never assert a known defect as success."""

from collections import Counter
import csv
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock
import subprocess

from tools.controller_fixture import compile_controller
from tools import replay_cm as r
from adapters.standby import StandbyCoordination


def inspect_dp(folder, root):
    """Real CM and archived failure evidence. No private spares and no Slurm daemons."""
    (alarm,) = [e for e in r.lines(folder / "watch/watch.jsonl") if e["kind"] == "H1"]
    b, loss = r.restore_dp(folder, root, [alarm])
    hosts = b["hosts"]
    kept = [h for i, h in enumerate(hosts) if i != loss["rank"]]
    job = r.manager(root, r.Site(hosts, kept, passed=kept))
    planner = job.ctx.sop_planner
    port = Mock(scope=(str(b["job"]), b["attempt"], b["epoch"]))
    port.reconcile.return_value = dict(JobId=str(b["job"]), NodeList=kept)
    owner = SimpleNamespace(port=port)
    session = StandbyCoordination(planner, owner, budget_ms=30000)
    try:
        plan, _ = r.tick(job)
        minimum = planner.dp.request["minimum"]
        if port.submit.called:
            port.readback.return_value = dict(
                status="NO_CAPACITY",
                request=session.need.request_id,
                new_host=None,
                allocation=kept,
            )
        # The existing runner stops on NO_CAPACITY. Check whether a caller
        # continuing to poll would get a fresh decision without intervention.
        for _ in range(2):
            plan, _ = r.tick(job)
        activation = session.activate_dp(plan)
        if minimum:
            assert session.hold and session.hold["reason"] == "capacity_exhausted"
            assert session.hold["request"] == planner.dp.request["request"]
            assert session.hold["committed"] == b["committed"]
            assert (Path(root) / "hold.json").exists() and activation is None
        else:
            assert activation["mode"] == "shrink" and not session.hold
            assert sorted(activation["rank_to_host"].values()) == sorted(kept)
            port.readback.assert_not_called()
        port.acknowledge.assert_not_called()
        port.reconcile.assert_called_once()
        return (
            minimum,
            port.submit.call_count,
            session.delivery["status"] if port.submit.called else "none",
            plan["action"],
            planner.dp.phase,
            (activation or {}).get("mode", "none"),
        )
    finally:
        session.close()


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    logging.disable(logging.WARNING)
    with TemporaryDirectory() as tmp:
        exe = compile_controller(Path(tmp), "q3_audit/closure")
        for case in ("normal", "move", "withdrawn", "mailbox", "hard", "unconfirmed"):
            print(subprocess.check_output([exe, case], text=True).strip(), flush=True)
    seen = Counter()
    with (r.ROOT / "results/q3-pregrant.csv").open() as source:
        for row in csv.DictReader(source):
            with TemporaryDirectory() as tmp:
                result = inspect_dp(r.OUTPUT / row["path"], Path(tmp))
            assert result[0] == int(row["dp_minimum"])
            seen[result] += 1
    print("CM rows | minimum, submitted, mock_reply, plan, DP phase, activation")
    for key, n in sorted(seen.items()):
        print(n, "|", *key)
    assert seen == {
        (0, 0, "none", "SHRINK", "ACTIVATING", "shrink"): 33,
        (1, 1, "NO_CAPACITY", "WAIT", "HOLD", "none"): 50,
    }


if __name__ == "__main__":
    main()
