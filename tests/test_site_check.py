"""A targeted query and its reply have no resource side effects."""

from contextlib import ExitStack
import pytest

from tools import replay_cm as r
from adapters.metastack.operations import SiteReview
from experiments.job_cycle.maintenance import Job, run


@pytest.fixture
def case(tmp_path):
    with ExitStack() as stack:
        a = Job(tmp_path, "4", ["a", "b", "c"], stack)
        check = SiteReview("maintenance")
        check.revise(1, {a.scope: (a.root, "c")})
        yield check, a


def test_two_jobs_and_changed_requirements(tmp_path):
    timeline = run(tmp_path / "multi")
    assert len(timeline) == 6
    assert timeline[0]["jobs"]["2"]["progress"] == "unconfirmed"
    assert timeline[-1]["jobs"]["1"]["allocation"] == "outside_job"


def test_no_new_training_evidence_no_positive_answer(case):
    check, a = case
    for _ in range(5):
        r.tick(a.m)
    result = check.status(a.scope, lambda _: a.read())
    assert result["use"] == "standby" and result["progress"] == "unconfirmed"
    assert not a.p.reports.last and not a.p.assistance.last and not a.s.activated
    a.step(2)
    assert check.status(a.scope, lambda _: a.read())["progress"] == "advanced"
    assert check.status(a.scope, lambda _: (a.scope, []))["allocation"] == "unknown"
    assert (
        check.status(a.scope, lambda _: (("4", "other", 1), ["a", "c"]))["allocation"]
        == "unknown"
    )
    assert (
        check.status(a.scope, lambda _: (a.scope, ["a", "b"]))["allocation"]
        == "outside_job"
    )


def test_does_not_offer_a_transferring_standby(case):
    check, a = case
    a.s.move = object()
    r.tick(a.m)
    assert check.status(a.scope, lambda _: a.read())["use"] == "transition"
    assert a.p.previous["action"] == "CONTINUE"


def test_exit_and_no_saved_update_are_independent_of_query(case):
    check, a = case
    check.revise(2, {a.scope: (a.root, "b")})
    r.append(a.root / "events/1.jsonl", a.record(1, kind="process_exit", code=3))
    assert r.tick(a.m)[0]["reason"] == "no_recovery_point"
    status = check.status(a.scope, lambda _: a.read())
    assert status["progress"] == "interrupted" and status["use"] == "training"
    assert a.p.assistance.last.reason == "no_recovery_point" and not a.p.reports.last


@pytest.mark.parametrize(
    "change",
    [
        {"case": "other"},
        {"revision": 0},
        {"revision": True},
        {"host": "b"},
        {"attempt": "foreign"},
        {"job_id": "0"},
        {"epoch": 1},
        {"epoch": False},
    ],
)
def test_old_or_misdirected_reply_is_unknown(case, change):
    check, a = case
    r.tick(a.m)
    a.step(2)
    file = a.root / "answer.json"
    answer = r.read(file)
    answer["question"].update(change)
    r.put(file, answer)
    assert check.status(a.scope, lambda _: a.read())["use"] == "unknown"


def test_superseded_issue_and_invalid_batch(case, tmp_path):
    check, a = case
    r.tick(a.m)
    a.step(2)
    assert check.status(a.scope, lambda _: a.read())["progress"] == "advanced"
    with pytest.raises(ValueError):
        check.revise(2, {a.scope: (a.root, "a"), ("8", "other", -1): (tmp_path, "z")})
    assert r.read(a.root / "question.json")["revision"] == 1
    new = SiteReview("different")
    new.revise(1, {a.scope: (a.root, "a")})
    for issue in (check, new):
        assert issue.status(a.scope, lambda _: a.read())["use"] == "unknown"


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        [],
        {},
        {"progress": "advanced", "common": True},
        {"use": "lend"},
        {"degraded": "0"},
    ],
)
def test_invalid_answer_cannot_approve_a_release(case, invalid):
    check, a = case
    r.tick(a.m)
    a.step(2)
    file = a.root / "answer.json"
    if isinstance(invalid, dict) and invalid:
        invalid = dict(r.read(file), **invalid)
    r.put(file, invalid)
    assert check.status(a.scope, lambda _: a.read()) == dict(
        allocation="held", use="unknown", progress="unconfirmed"
    )


def test_wrong_question_cannot_change_a_plan(case):
    check, a = case
    file = a.root / "question.json"
    original = r.read(file)
    for attempt in (dict(original, job_id="9"), dict(original, epoch=3), [], None):
        r.put(file, attempt)
        assert r.tick(a.m)[0]["action"] == "CONTINUE"
        assert not (a.root / "answer.json").exists()
    with pytest.raises(ValueError):
        check.revise(1, {a.scope: (a.root, "a")})
    with pytest.raises(ValueError):
        check.revise(2, {a.scope: (a.root, "a"), ("7", "other", 2): (a.root, "b")})
    check.revise(3, {})
    r.tick(a.m)
    r.put(file, original)
    r.tick(a.m)
    assert not (a.root / "answer.json").exists()
