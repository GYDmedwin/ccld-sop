"""Exercise the real Job publisher with process and step records from a fixture."""

from contextlib import closing
from dataclasses import replace
from unittest.mock import Mock

import pytest

from adapters.coordination import Coordination
from tests.test_elastic import BASE, SLOTS, FAST
from tests.test_cm import checkpoint, feed
from tools import replay_cm as r


def worker(m, rank, host, device, step, *, samples=None, exit=False):
    inbox = m.ctx.sop_inbox
    epoch = inbox.binding["epoch"]
    event = dict(
        **inbox.binding,
        instance=f"p{epoch}_{rank}",
        rank=rank,
        host=host,
        device=device,
        pid=100 * epoch + 10 + rank,
    )
    name = event["instance"] + ".jsonl"
    if exit:
        r.append(inbox.root / "events" / name, dict(event, kind="process_exit", code=9))
        return
    if step == (3 if epoch else 1):
        r.append(inbox.root / "events" / name, dict(event, kind="process_start"))
    r.append(
        inbox.root / "steps" / name,
        dict(
            event,
            kind="step_end",
            iteration=step,
            consumed_samples=samples if samples is not None else step * 8,
            skipped=False,
        ),
    )


def manager(root, epoch, slots, groups, *, fault=None):
    root.mkdir()
    save = root.parent / "ckpt"
    meta = dict(
        job="train",
        attempt="run",
        epoch=epoch,
        step_receipts=True,
        checkpoint=str(save),
    )
    if epoch:
        meta["resume_step"] = 2
    r.create_inbox(
        root,
        meta,
        dict(
            world_size=len(slots),
            groups=[dict(axis=a, ranks=list(g)) for a, g in groups],
        ),
    )
    m = r.manager(root, r.Site(["a", "b"], ["a", "b"], ["a", "b"]))
    for step in range(3 if epoch else 1, 4):
        for i, (host, device) in enumerate(slots):
            worker(m, i, host, device, step, samples=22 if fault == "cursor" else None)
    if epoch:
        feed(
            m,
            r.EventType.LOG_MONITOR,
            type="checkpoint_loaded",
            iteration=2,
            path=str(save),
        )
    else:
        checkpoint(m, 2)
    r.tick(m)
    return m


@pytest.fixture
def run(tmp_path):
    def create(case="ok", *, port=None):
        old = manager(
            tmp_path / "old",
            0,
            SLOTS,
            (("DP", (0, 2)), ("DP", (1, 3)), ("TP", (0, 1)), ("TP", (2, 3))),
        )
        p = old.ctx.sop_planner
        if port is None:
            port = Mock(requires_executor=True, scope=("7", "run", 0))
            port.reconcile.return_value = {"JobState": "RUNNING"}
        s = Coordination(p, port, port.scope[0], budget_ms=200)
        evidence = Mock(return_value=BASE)

        def retire(action):
            assert tuple(zip(action["hosts"], action["devices"])) == SLOTS
            assert "partition" not in action
            assert sorted(action["old_instances"]) == sorted(
                p.view.instances[i]["instance"] for i in range(4)
            )
            if case == "retired_device":
                evidence.return_value = replace(
                    BASE, usable_bytes=dict(zip(SLOTS, (10, 20, 0, 0)))
                )
            if case == "replaced_save":
                evidence.return_value = replace(BASE, checkpoint_id="rewritten")
            return (
                action["old_instances"][:-1]
                if case == "writer"
                else action["old_instances"]
            )

        def launch(action):
            spec = action["partition"]
            slots = list(zip(action["hosts"], action["devices"]))
            if case == "device":
                slots[2] = SLOTS[2]
            groups = spec["groups"]
            if case == "topology":
                groups = [g for g in groups if g[0] != "TP"]
            new = manager(tmp_path / "new", action["epoch"], slots, groups, fault=case)
            digests = dict(enumerate(FAST.shard_digests))
            if case == "optimizer":
                digests[1] = "old-optimizer"
            return (
                action["request"],
                new.ctx.sop_inbox,
                digests if case != "missing" else None,
            )

        s.bind_checkpoint(
            Mock(side_effect=retire), Mock(side_effect=launch), elastic=evidence
        )
        s.enable_execution()
        assert r.tick(old)[0]["action"] == "CONTINUE"
        evidence.assert_not_called()
        worker(old, 2, *SLOTS[2], 3, exit=True)
        return old, s, evidence

    return create


def test_managed_reshard_uses_only_existing_devices(run):
    job, s, _ = run()
    with closing(s):
        plan, _ = r.tick(job)
        assert plan["action"] == "SHRINK" and plan["scope"] == "elastic_checkpoint"
        assert plan["partition"]["name"] == "tp3"
        assert plan["partition"]["devices"] == ["0", "1", "1"]
        assert (
            s.proof["loaded"] == 2
            and s.proof["first"] == 3
            and s.proof["digests_checked"]
        )
        assert s.proof["hosts"] == ("a", "a", "b")
        assert s.planner.reports.last.action == "shrink"
        assert r.tick(job)[1] == "NONE"
        s.checkpoints.launch.assert_called_once()
        s.port.submit.assert_not_called()
        s.port.release.assert_not_called()
        s.port.acknowledge.assert_not_called()


def test_host_loss_with_no_local_layout_keeps_the_existing_request_path(run):
    job, s, reader = run()
    with closing(s):
        job.slurm_mgr.assigned.remove("b")
        reader.return_value = replace(BASE, profiles=(FAST,))
        plan, _ = r.tick(job)
        assert plan["action"] == "WAIT" and plan["reason"] == "no_authorized_spare"
        assert s.need.minimum == 1 and s.need.retained == ("a",)
        s.port.submit.assert_called_once()
        s.checkpoints.retire.assert_not_called()


def test_unknown_device_holds_before_retirement(run):
    job, s, reader = run()
    with closing(s):
        reader.return_value = None
        plan, _ = r.tick(job)
        assert plan["action"] == "WAIT" and plan["reason"] == "unverified_partition"
        assert s.assistance.last.reason == "unverified_partition"
        s.checkpoints.retire.assert_not_called()
        s.port.submit.assert_not_called()


@pytest.mark.parametrize(
    "case",
    [
        "writer",
        "retired_device",
        "replaced_save",
        "device",
        "topology",
        "cursor",
        "optimizer",
        "missing",
    ],
)
def test_reshard_checks_both_sides_of_retirement(run, case):
    job, s, _ = run(case)
    with closing(s):
        with pytest.raises(ValueError):
            r.tick(job)
        assert s.hold and s.hold["reason"] == "restart_unconfirmed"
        if case in ("writer", "retired_device", "replaced_save"):
            s.checkpoints.launch.assert_not_called()
        assert not s.proof and not s.resumption
        s.port.submit.assert_not_called()


def test_late_advisory_quote_does_not_block_a_local_restart(run):
    from concurrent.futures import Future

    job, s, _ = run()
    with closing(s):
        advisory = Future()
        s.pending = (None, advisory)
        assert r.tick(job)[0]["action"] == "WAIT"
        s.checkpoints.retire.assert_not_called()
        advisory.set_result(None)
        assert r.tick(job)[0]["action"] == "SHRINK"
        assert not s.pending and s.proof


def test_fixed_restart_is_not_safe_after_a_late_device_loss(run):
    job, s, reader = run()
    with closing(s):
        reader.side_effect = [
            replace(BASE, usable_bytes=dict.fromkeys(SLOTS, 20)),
            BASE,
        ]
        with pytest.raises(ValueError, match="obsolete elastic"):
            r.tick(job)
        assert s.hold and not s.proof
        s.checkpoints.retire.assert_not_called()
        s.checkpoints.launch.assert_not_called()


def test_device_loss_before_stop_cannot_retarget_published_command(run):
    job, s, reader = run()
    with closing(s):
        reader.side_effect = [BASE, replace(BASE, profiles=(BASE.profiles[0],))]
        with pytest.raises(ValueError, match="obsolete elastic"):
            r.tick(job)
        assert s.hold and not s.proof
        s.checkpoints.retire.assert_not_called()
        s.checkpoints.launch.assert_not_called()
