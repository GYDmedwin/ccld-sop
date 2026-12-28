"""Replay single-DP execution receipts through the job manager's publish path."""

from contextlib import closing, nullcontext
from unittest.mock import Mock, patch

import pytest

from adapters.standby import StandbyCoordination
from tools.replay_cm import OUTPUT, Site, lines, manager, put, read, restore_dp, tick


@pytest.mark.parametrize(
    "sample, fault",
    [
        ("w0/c", None),  # shrink within the allocation
        ("w2/h", None),  # replace on delivery
        ("w2/h", "old_epoch"),
        ("w2/h", "divergent_update"),
        ("w2/h", "foreign_completion"),
        ("w2/h", "timeout_first"),
        ("w2/h", "timeout_final"),
    ],
)
def test_automatic_dp_execution(tmp_path, sample, fault):
    archive = OUTPUT / "CCLD-Q3-Joint/result/live" / sample
    inputs = (
        "capacity.jsonl",
        "watch/watch.jsonl",
        "state.json",
        "process_exit.json",
        "domain-0.json",
        "domain-1.json",
        "plan.json",
        "first_commit.json",
        "committed.json",
    )
    if not all((archive / name).is_file() for name in inputs):
        pytest.skip("optional Q3 joint execution archive unavailable")
    events = {e["event"]: e for e in lines(archive / "capacity.jsonl")}
    (alarm,) = [e for e in lines(archive / "watch/watch.jsonl") if e["kind"] == "H1"]
    state, loss = restore_dp(archive, tmp_path, [alarm])
    hosts = state["hosts"]
    kept = [h for rank, h in enumerate(hosts) if rank != loss["rank"]]
    site = Site(hosts, kept, passed=kept)
    job = manager(tmp_path, site)
    planner = job.ctx.sop_planner
    port = Mock(scope=(state["job"], state["attempt"], state["epoch"]))
    port.reconcile.return_value = dict(JobState="RUNNING", JobId=state["job"])
    port.acknowledge.return_value = events["verified"]["reply"]

    def deliver():
        receipt = events["readback"]["receipt"]
        site.assigned = receipt["allocation"].copy()
        site.passed.update(site.assigned)
        return receipt

    port.readback.side_effect = deliver
    reads = []

    def reader(name):
        # The plan must already have reached the actuator. No ACK is due yet.
        assert read(tmp_path / "plan.json") == read(archive / "plan.json")
        port.acknowledge.assert_not_called()
        reads.append(name)
        row = read(archive / name)
        if name == "first_commit.json":
            put(tmp_path / "domain-1.json", read(archive / "domain-1.json"))
            if fault == "timeout_first":
                raise TimeoutError(name)
            if fault == "old_epoch":
                row["epoch"] = state["epoch"]
            if fault == "divergent_update":
                row["proofs"][0]["update"]["state"] = "divergent"
        elif name == "committed.json":
            if fault == "timeout_final":
                raise TimeoutError(name)
            if fault == "foreign_completion":
                row["request"] = "foreign"
        return row

    with closing(StandbyCoordination(planner, port=port, budget_ms=30000)) as session:
        session.enable_execution(read_dp=reader)
        # Reuse only the random correlation ID. The planner selects the action.
        token = read(archive / "first_commit.json")["request"]
        with patch(
            "cluster_manager.runtime.recovery_policy.token_hex", return_value=token
        ):
            tick(job)
        if sample == "w2/h":
            port.submit.assert_called_once()
            assert not reads and not (tmp_path / "plan.json").exists()
            tick(job)  # allocation readback, before the planner rechecks the hosts
            bad = fault in ("old_epoch", "divergent_update", "foreign_completion")
            with pytest.raises(ValueError) if bad else nullcontext():
                tick(job)
        else:
            port.submit.assert_not_called()
            port.readback.assert_not_called()
        assert planner.previous["request"] == token
        assert planner.previous["mode"] == "managed"
        # Re-polling the old generation must not repeat either an uncertain
        # operation or one that has already been confirmed.
        observed = reads.copy()
        tick(job)
        assert reads == observed and reads[0] == "first_commit.json"
        report = planner.reports.last
        assert report.operation == token and report.revision == 1
        assert report.action == ("shrink" if sample == "w0/c" else "replace")
        if fault:
            assert report.result == "unconfirmed" and report.common is None
            assert session.proof is None and session.hold["request"] == token
            assert read(tmp_path / "hold.json") == session.hold
            assert bool(session.hold["first"]) == (
                fault in ("foreign_completion", "timeout_final")
            )
            port.acknowledge.assert_not_called()
            port.release.assert_not_called()
        else:
            assert report.result == "resumed" and report.common == report.basis + 1
            assert reads == ["first_commit.json", "committed.json"]
            assert not session.hold and planner.dp.phase == "VERIFIED"
            assert (
                session.proof == planner.dp.first_commit == events["verified"]["first"]
            )
            if sample == "w2/h":
                port.acknowledge.assert_called_once_with(planner.dp.plan)
            else:
                port.acknowledge.assert_not_called()
