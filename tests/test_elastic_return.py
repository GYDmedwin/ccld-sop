"""An ETA is optional. A current allocation and verified full checkpoint are not."""

from contextlib import closing, contextmanager
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from tools import replay_cm as replay
from adapters.elastic_return import ReturnToSize
from adapters.impact import JobReports
from adapters.megatron_elastic import groups, original_index, digest
from adapters.performance import consider
from adapters.sharing import Sharing
from ccld_sop.capacity import Quote
from ccld_sop.policy import Action, Evidence, Resources, decide


def index():
    return [[digest(i), digest(i + 1)] for i in range(0, 8, 2)] * 3


def test_split_index():
    assert original_index(index(), 4, 2, 2, 3) == [digest(i) for i in range(8)]
    a = index()
    a[-1] = ["stale", digest(7)]
    for bad in (a, index()[:-1], index()[:-1] + [[]]):
        with pytest.raises(ValueError):
            original_index(bad, 4, 2, 2, 3)


@pytest.fixture
def job(tmp_path):
    with reduced(tmp_path) as session:
        yield session


@contextmanager
def reduced(tmp_path, port=None):
    def inbox(slots, axes, step, epoch, start):
        view = NS(
            world=len(slots),
            attempt="run",
            epoch=epoch,
            groups=axes,
            checkpoint=tmp_path,
            unavailable=set(),
            exits={},
            loaded=start,
            steps=NS(
                common=step,
                updated=step,
                samples=step * 12,
                issue=None,
                expected_load=start,
                first_after_load=start + 1,
            ),
            instances={
                i: dict(host=h, device=d, instance=f"{epoch}-{i}")
                for i, (h, d) in enumerate(slots)
            },
        )
        return NS(
            job="J",
            view=view,
            binding=dict(attempt="run", epoch=epoch),
            skipped=False,
            root=tmp_path / str(epoch),
        )

    init = tuple((h, str(i)) for h in "ab" for i in range(8))
    small = tuple(t for t in init if int(t[1]) < 6)
    new = inbox(small, groups(2, 2, 3), 100, 1, 80)
    p = NS(
        inbox=new,
        view=new.view,
        manager=NS(job_name="J", log_monitor=NS(train_samples=2400)),
        executor=None,
        root=tmp_path,
        updated=100,
        refresh=False,
    )
    p.view.point = 80
    p.view.candidate = lambda: p.view.point
    p.probe = lambda *args: Resources(
        frozenset("abc"), spares=("c",), owned=frozenset("abc")
    )
    parts = tuple(digest([digest(i)]) for i in range(8)) * 2
    layout = ReturnToSize(
        "run",
        1,
        init,
        groups(4, 2, 2),
        ("b", "6"),
        12,
        256,
        (0.5,) * 16,
        lambda step: (f"verified-{step}", step * 12, parts),
    )
    if port is None:
        port = Mock(devices_per_host=8)
        port.acknowledge.return_value = {"ok": True}
        port.release.side_effect = lambda request, host, kept: kept
        port.quote.side_effect = lambda req: Quote(req, None, None)
        port.status.return_value = "QUEUED"
    else:
        new.root.mkdir()
        p.reports = JobReports(new, port.scope[0])

    def launch(cmd):
        big = inbox(
            tuple(zip(cmd["hosts"], cmd["devices"])),
            layout.groups,
            cmd["checkpoint"] + 1,
            2,
            cmd["checkpoint"],
        )
        return cmd["request"], big, dict(enumerate(parts))

    for step in (80, 120):
        folder = tmp_path / f"iter_{step:07d}"
        folder.mkdir()
        (folder / "0.pt").write_bytes(b"x")
    s = Sharing(
        p,
        port,
        "1",
        profile=dict(bottleneck_host="b", pause_s=30),
        dual=True,
        budget_ms=60000,
    )
    s.bind_checkpoint(
        Mock(side_effect=lambda cmd: cmd["old_instances"]), Mock(side_effect=launch)
    )
    s.bind_return(layout, {i: 1.0 for i in range(80, 201)})
    with closing(s):
        yield s


def review(s, step):
    p = s.planner
    p.view.steps.common = p.view.steps.updated = p.updated = step
    p.view.steps.samples = step * 12
    evidence = Evidence(s.checkpoints.layout.hosts, step)
    s.poll()
    plan, report = consider(p, evidence, {}, decide(evidence), 0)
    s.evaluate(evidence, plan, report)
    return plan, report


def acquire(s):
    plan, report = review(s, 100)
    assert plan.action == Action.CONTINUE and report["verdict"] == "no_offer"
    s.pending[1].result(timeout=3)
    plan, report = review(s, 100)
    assert plan.action == Action.CONTINUE and report["saved_s"] == pytest.approx(10)
    assert s.move.minimum == 0 and not s.grant
    assert not s.checkpoints.retire.called
    s.port.status.return_value = "OFFER"
    s.port.readback.return_value = dict(
        status="DELIVERED",
        new_host="c",
        allocation=list("abc"),
        request=s.move.request_id,
    )
    review(s, 101)
    assert s.grant and not s.checkpoints.retire.called


def test_late_delivery_with_old_checkpoint_returns_unneeded_spare(job):
    acquire(job)
    plan, report = review(job, 120)
    assert report["saved_s"] == pytest.approx(-10) and plan.action == Action.CONTINUE
    assert not job.move and not job.grant and not job.checkpoints.retire.called
    assert job.port.release.call_args.args[1:] == ("c", ["a", "b"])


def test_advance_checkpoint_authorizes_growth_and_ack_follows_new_ranks(job):
    acquire(job)
    job.planner.view.point = 120
    plan, report = review(job, 120)
    assert report["saved_s"] == pytest.approx(10) and plan.action == Action.REPLACE
    assert plan.partition["consumed_samples"] == 1440 and plan.from_step == 120
    assert plan.target == tuple("a" * 8 + "c" * 8)
    proof = job.handover(job.approval)
    assert proof["first"] == 121 and proof["digests_checked"]
    ack = job.port.acknowledge.call_args.args[0]
    assert ack["failed"] == 8 and ack["rank_to_host"]["8"] == "c"
    assert job.port.release.call_args.args[1:] == ("b", ["a", "c"])
    assert [x["event"] for x in replay.lines(job.log)][-4:] == [
        "activate",
        "resumed",
        "verified",
        "release",
    ]


def test_quote_refresh_keeps_one_request_and_withdraws(job):
    review(job, 100)
    job.pending[1].result(timeout=3)
    review(job, 100)
    req = job.move
    job.planner.view.point = 105
    review(job, 105)
    assert job.move == req and job.port.move.call_count == 2
    assert job.port.move.call_args.args[2].replay == 0
    review(job, 195)
    assert not job.move
    job.port.cancel.assert_called_once_with(req)
    assert not job.checkpoints.retire.called


@pytest.mark.parametrize(
    "fault", ["stale", "layout", "epoch", "duration", "digest", "sample"]
)
def test_invalid_evidence_never_retires_reduced_group(job, fault):
    acquire(job)
    if fault == "duration":
        job.durations[90] = float("nan")
    elif fault == "epoch":
        job.planner.inbox.binding["epoch"] = 2
    elif fault in ("digest", "sample"):
        job.elastic_return = replace(
            job.elastic_return,
            read=lambda step: (
                "wrong",
                step * 12 + (fault == "sample"),
                tuple(str(i) for i in range(16)) if fault == "digest" else ("ok",) * 16,
            ),
        )
    plan, report = review(job, 101)
    if fault in ("stale", "layout"):
        assert job.approval
        if fault == "stale":
            job.planner.view.point = 101
        else:
            job.approval["partition"]["devices"][0] = "4"
        with pytest.raises(ValueError):
            job.handover(job.approval)
    else:
        assert not job.approval
    assert not job.checkpoints.retire.called
    assert not job.port.acknowledge.called


def test_change_during_retirement_holds_grant(job):
    acquire(job)
    review(job, 101)

    def changed(cmd):
        job.planner.view.point = 101
        return cmd["old_instances"]

    job.checkpoints.retire.side_effect = changed
    with pytest.raises(ValueError, match="partition changed"):
        job.handover(job.approval)
    assert job.hold and not job.checkpoints.launch.called
    assert not job.port.acknowledge.called and not job.port.release.called


def test_cold_or_faster_group_never_requests_a_move(job):
    plan, report = review(job, 90)
    assert plan.action == Action.CONTINUE and report["verdict"] == "waiting_for_window"
    job.durations.update(dict.fromkeys(range(80, 101), 0.4))
    plan, report = review(job, 100)
    assert plan.action == Action.CONTINUE and report["verdict"] == "no_training_loss"
    assert not job.port.quote.called and not job.port.move.called


def test_failed_quote_does_not_act_as_unknown_eta(job):
    job.port.quote.side_effect = TimeoutError("quote")
    review(job, 100)
    assert isinstance(job.pending[1].exception(timeout=3), TimeoutError)
    plan, report = review(job, 100)
    assert plan.action == Action.CONTINUE and report["verdict"] == "no_offer"
    assert not job.port.move.called and not job.checkpoints.retire.called


def test_wrong_restored_digest_cannot_release_source(job):
    acquire(job)
    review(job, 101)
    launch = job.checkpoints.launch.side_effect

    def damaged(cmd):
        token, inbox, digests = launch(cmd)
        digests[8] = "wrong"
        return token, inbox, digests

    job.checkpoints.launch.side_effect = damaged
    with pytest.raises(ValueError, match="elastic state"):
        job.handover(job.approval)
    assert job.hold and not job.port.acknowledge.called and not job.port.release.called
