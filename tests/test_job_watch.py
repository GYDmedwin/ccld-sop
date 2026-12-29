"""An expired Job heartbeat alone proves neither a worker loss nor a free node."""

import time
import pytest
from tests.test_cm import task, tick, update, append, write, put
from adapters.job_link import AwaitHandback, JobLink, read
from adapters.metastack.incidents import IncidentDesk
from adapters.metastack.watch import JobWatch

SCOPE = ("train", "attempt1", 3)


@pytest.fixture
def site(tmp_path):
    (tmp_path / "observations").mkdir(exist_ok=True)
    return JobWatch(
        IncidentDesk(tmp_path / "desk"),
        SCOPE,
        tmp_path,
        lambda j: (SCOPE, ["a", "b"]),
        age=10,
        stall=20,
    )


def manager(task, site):
    return JobLink(task.ctx.sop_planner, "train", site.lookup, interval=0)


def expire(site):
    path = site.root / "job-link.json"
    put(path, dict(read(path), observed_ns=1))
    assert site.poll() == "site"


def observation(site, step, ranks=(0, 1)):
    for rank in ranks:
        append(
            site.root / f"observations/p{rank}.jsonl",
            dict(
                source="steps",
                kind="step_observation",
                attempt="attempt1",
                epoch=3,
                rank=rank,
                instance=f"p{rank}",
                pid=100 + rank,
                iteration=step,
                observed_ns=time.time_ns(),
            ),
        )
    site.inbox.next_poll = 0
    site.poll()
    return site.record["progress"]


def lost(task, site):
    update(task, 1)
    with manager(task, site) as link:
        tick(task)
        assert site.poll() == "job" and not site.inbox
        with pytest.raises(RuntimeError, match="already supervised"), manager(
            task, site
        ):
            pass
    assert not link.sync()
    with pytest.raises(AwaitHandback), manager(task, site):
        pass
    expire(site)
    assert observation(site, 1) == "unknown"


def test_evidence(task, site):
    lost(task, site)
    update(task, 2)
    assert observation(site, 2) == "advancing"
    site.record["changed"] -= int(30e9)
    assert observation(site, 2) == "stalled"
    assert observation(site, 2) == "stalled"
    assert len(site.desk.deliveries) == 2
    update(task, 3, skipped=True)
    assert observation(site, 3) == "unknown"
    update(task, 4)
    assert observation(site, 4) == "advancing"
    site.inbox.coverage.reports[1]["observed_ns"] = 1
    assert observation(site, 4, [0]) == "unknown"
    write(task, 1, "process_exit", code=-9)
    assert observation(site, 4) == "interrupted"
    assert not site.desk.status("train")["closed"]


def test_return_requires_current_owner_and_obligations(task, site):
    lost(task, site)
    update(task, 2)
    assert observation(site, 2) == "advancing"
    with manager(task, site) as first:
        assert tick(task)[1] == "NONE"
        assert site.poll() == "site"
        assert not first.sync()
        stale = first.accepted
        assert stale
    assert site.poll() == "site"  # A dead candidate's acceptance is not enough.
    with manager(task, site) as new:
        assert not new.sync()
        assert site.poll() == "site"
        assert not new.sync() and new.accepted != stale
        old = new.accepted
        key = "train/attempt1/3/IMPACT/example"
        site.desk.cases[key] = dict(
            job="train",
            attempt="attempt1",
            epoch=3,
            kind="IMPACT",
            id="example",
            result="resumed",
            performance="pending",
            revision=1,
        )
        assert site.poll() == "site" and site.record["offer"]["token"] != old
        assert not new.sync() and new.duties == {"training": [key]}
        site.desk.cases[key]["revision"] = 2
        assert site.poll() == "site"
        assert not new.sync()
        assert site.desk.case_status(key)["pending"]["supervision"]
        assert site.poll() == "job" and new.sync()
        assert site.record["owner"] == new.boot
        assert site.desk.case_status(key)["pending"]["training"] == [key]
        assert not site.desk.case_status(key)["closed"]
        site.desk.cases[key].update(revision=3, performance="stable")
        assert site.desk.case_status(key)["closed"]
        assert site.poll() == "job" and not site.inbox
        expire(site)
        assert not new.sync()
        assert site.record["offer"]["token"] != new.accepted


def test_wrong_allocation_and_terminal(task, site):
    lost(task, site)
    site.lookup = lambda j: (SCOPE, ["a", "c"])
    with manager(task, site) as link:
        assert not link.sync()
        assert site.poll() == "site"
        assert not link.sync() and not link.accepted
        assert site.poll() == "site"
    site.lookup = lambda j: (("train", "other", 3), ["a", "b"])
    assert site.poll() == "site" and not site.record["offer"]["ready"]
    with pytest.raises(ValueError):
        site.desk.confirm_end(SCOPE, "completed", None)
    site.desk.confirm_end(SCOPE, "completed", dict(result="done"))
    assert site.poll() == "terminal"
    assert site.desk.status("train")["observed"]


def test_foreign(task, site):
    assert site.poll() == "unregistered"
    put(site.root / "job-link.json", dict(scope=["train", "other", 3], observed_ns=0))
    assert site.poll() == "foreign" and not site.record
    assert not (site.root / "duty.json").exists()


def test_loss_with_worker_exit(task, site):
    lost(task, site)
    write(task, 1, "process_exit", code=-9)
    assert observation(site, 1) == "interrupted"
    with manager(task, site) as link:
        assert site.poll() == "site"
        # The old snapshot still lacks the exit.
        assert not link.sync() and not link.accepted
        assert link.planner.reroute({})["action"] == "WAIT"
        assert not (site.root / "reroute.jsonl").exists()
        tick(task)
        assert link.accepted
        assert site.poll() == "job"
        assert link.sync()
        assert 1 in link.planner.view.exits


def test_outstanding_transfer_held_until_fenced(task, site):
    key = "train/aa"
    site.desk.transfers[key] = dict(
        job="train", request="aa", status="DELIVERED", target="c", source="b"
    )
    calls = []

    def reconcile(desk, scope, root, hosts):
        calls.append(scope)
        return "review"

    with manager(task, site):
        expire(site)
        assert site.poll(reconcile) == "site"
        assert not calls and not site.record["offer"]["ready"]
    with pytest.raises(AwaitHandback), manager(task, site):
        pass
    assert site.poll(reconcile) == "site"
    assert calls == [list(SCOPE)]
    site.desk.confirm_end(SCOPE, "failed", {"state": "FAILED"})
    assert site.poll() == "terminal"
    assert site.desk.status("train")["pending"]["transfer"] == [key]
    assert not site.desk.status("train")["closed"]


def test_observation_restart_and_lost_reply(task, site):
    lost(task, site)
    update(task, 2)
    assert observation(site, 2) == "advancing"
    with manager(task, site) as link:
        assert tick(task)[1] == "NONE"
        assert site.poll() == "site"
        assert not link.sync() and link.accepted
        old = read(link.offer)
        assert site.poll() == "job"
        put(link.offer, old)  # site saved, final reply to Job lost
        other = JobWatch(
            IncidentDesk(site.desk.root), SCOPE, site.root, site.lookup, age=10
        )
        assert other.poll() == "job" and link.sync()
        assert other.record["incident"] == site.record["incident"]
        assert len(other.desk.deliveries) == 1


@pytest.mark.parametrize(
    "change",
    [
        "attempt",
        "missing",
        "step",
        "hosts",
        "digest",
        "instances",
        "source",
        "epoch",
        "duplicate",
    ],
)
def test_no_guessing_activation(change):
    from adapters.metastack.reconcile import _verified
    from ccld_sop.capacity import Request

    req = Request(*SCOPE, "0123456789abcdef", 41, 0, 1, ("a", "b"))
    target = ["a", "c"]
    plan = dict(
        job="train",
        request=req.request_id,
        attempt=req.attempt,
        epoch=4,
        hosts=target,
        checkpoint=32,
    )
    marker = dict(
        job="train",
        request=req.request_id,
        attempt=req.attempt,
        epoch=3,
        action="REPLACE",
        original=list(req.retained),
        target=target,
        from_step=32,
    )
    proof = dict(
        request=req.request_id,
        epoch=4,
        hosts=target,
        instances=["q0", "q1"],
        loaded=32,
        first=33,
        digests_checked=True,
    )
    rows = [dict(event="activate", plan=plan), dict(event="resumed", proof=proof)]

    def verify():
        return _verified(rows, marker, req, "c", "b")

    assert verify() == target
    if change == "attempt":
        marker["attempt"] = "stale"
    if change == "missing":
        rows.pop()
    if change == "step":
        proof["first"] = 32
    if change == "hosts":
        proof["hosts"] = ["a", "b"]
    if change == "digest":
        proof["digests_checked"] = False
    if change == "instances":
        proof["instances"] = ["q0", "q0"]
    if change == "source":
        marker["original"] = ["a", "x"]
    if change == "epoch":
        proof["epoch"] = 3
    if change == "duplicate":
        rows.append(rows[-1])
    with pytest.raises(ValueError):
        verify()
