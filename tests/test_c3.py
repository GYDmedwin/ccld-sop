"""The private station only acts on controller receipts, never on a training log."""

import json
from unittest.mock import Mock
import pytest
from tests.test_assistance import wire, controller, native
from adapters.metastack.incidents import IncidentDesk, SiteInbox

T = "a" * 16
OP = "b" * 16
SCOPE = ("1", "attempt1", 3)


def help_record(extra="", **kw):
    return "SOP_SITE HELP job=1 record=" + wire(**kw) + extra


def impact(result="resumed", rev=1, rate="pending", rc=0, action="replace", step=9):
    check = "restart_unconfirmed" if result == "unconfirmed" else "-"
    loss = "500" if rate == "degraded" else "-"
    return (
        f"SOP_SITE IMPACT job=1 notify={int(result!='applied')} rc={rc} record="
        f"SOP3:IMPACT:attempt1/3/{rev}/{130+rev}/{OP}/{action}/{result}/8/{step}/{rate}/{loss}/-/{check}"
    )


def resource(status):
    return (
        f"SOP_SITE RESOURCE job=1 request={OP} status={status} source=v0001 ticket={T}"
    )


def device(state, drain=0):
    return f"SOP_SITE DEVICE job=1 node=v0001 ticket={T} state={state} drain={drain}"


def notice(desk):
    return [v["kind"] for v in desk.deliveries.values()]


def test_controller_round_trip(controller):
    assert controller.send(wire() + "/interrupted").rc == 0
    assert controller.send(wire(revision=2) + "/unknown").rc
    assert controller.send(wire(revision=2, state="withdrawn") + "/advanced").rc
    assert controller.send(wire(revision=2, state="withdrawn")).rc == 0
    receipt = controller.send(impact().split("record=")[1])
    assert receipt.rc == 0 and "Loaded step 8" in receipt.notice
    assert "repeated" in receipt.notice and "not yet been verified" in receipt.notice


def test_retry_and_partial_tail(tmp_path):
    log = tmp_path / "ctld.log"
    first = help_record("/interrupted")
    log.write_text(
        "[123] " + first + "\n" + "untrusted " + first + "\n" + impact(rc=7)[:-1]
    )
    desk = IncidentDesk(tmp_path)
    desk.poll(log)
    assert notice(desk) == ["review", "blocked"]
    desk.deliver(Mock(side_effect=OSError))
    assert len(desk.status("1")["pending"]["dispatch"]) == 2
    desk = IncidentDesk(tmp_path)
    desk.poll(log)
    site = Mock()
    site.run.side_effect = RuntimeError
    sink = SiteInbox(site, tmp_path / "inbox")
    desk.deliver(sink)
    with log.open("a") as f:
        f.write("-\n" + impact(rc=7) + "\n")
    desk.poll(log)
    desk.deliver(sink)
    assert notice(desk) == ["review", "blocked", "impact"]
    assert len(list((tmp_path / "inbox").rglob("*.json"))) == 3
    assert all(n["route"] == "inbox" for n in desk.deliveries.values())
    log.write_text("")
    with pytest.raises(RuntimeError):
        desk.poll(log)


def test_no_fabricated_user_alarm(tmp_path):
    desk = IncidentDesk(tmp_path)
    desk.consume(help_record())
    key = next(iter(desk.cases))
    desk.check_progress(key, tmp_path, "v0001", lambda _: (SCOPE, ["v0001"]))
    assert notice(desk) == ["review"]
    q = json.loads((tmp_path / "question.json").read_text())
    (tmp_path / "answer.json").write_text(
        json.dumps(dict(question=q, use="training", progress="interrupted", common=9))
    )
    desk.check_progress(
        key, tmp_path, "v0001", lambda _: (("1", "attempt1", 4), ["v0001"])
    )
    assert notice(desk) == ["review"]
    desk.check_progress(key, tmp_path, "v0001", lambda _: (SCOPE, ["v0001"]))
    assert notice(desk) == ["review", "blocked"]
    desk.consume(help_record(revision=2, state="withdrawn"))
    assert desk.status("1")["pending"]["training"]
    desk.consume(impact())
    assert desk.status("1")["closed"]
    assert [n["route"] for n in desk.deliveries.values()] == [
        "superseded",
        "superseded",
        "slurm",
    ]


def test_claim_is_not_closure(tmp_path):
    desk = IncidentDesk(tmp_path)
    desk.consume(help_record("/interrupted"))
    key = next(iter(desk.cases))
    desk.claim(key, 1, "oncall")
    for actor, rev in [("other", 1), ("oncall", 2)]:
        with pytest.raises(ValueError):
            desk.operator(key, rev, actor, "checkpoint", "record")
    desk.operator(key, 1, "oncall", "checkpoint", "record")
    desk.deliver(lambda *_: "inbox")
    assert desk.status("1")["pending"]["help"] == [key]
    with pytest.raises(ValueError):
        desk.operator(key, 1, "oncall", "resolved", "seen")
    desk.confirm_end(SCOPE, "failed", "verified job outcome")
    assert not desk.status("1")["closed"]
    desk.operator(key, 1, "oncall", "resolved", "outcome verified")
    assert desk.status("1")["closed"]
    assert not desk.status("2")["closed"]


def test_release_ticket_outlives_final_update(tmp_path):
    desk = IncidentDesk(tmp_path)
    desk.consume(impact())
    desk.consume(resource("DELIVERED"))
    desk.consume(device("CHECKING"))
    desk.consume(help_record("/advanced", request=OP, reason="unconfirmed_completion"))
    old = next(k for k in desk.cases if "/HELP/" in k)
    desk.consume(help_record(epoch=4, ticket="e" * 16))
    desk.consume(help_record(revision=2, epoch=4, ticket="e" * 16, state="withdrawn"))
    assert "blocked" not in notice(desk)
    desk.deliver(lambda *_: "inbox")
    with pytest.raises(ValueError):
        desk.confirm_end(SCOPE, "completed", "old")
    desk.confirm_end(("1", "attempt1", 4), "completed", "last step")
    desk = IncidentDesk(tmp_path)
    desk.claim(old, 1, "site")
    with pytest.raises(ValueError):
        desk.operator(old, 1, "site", "resolved", "gone")
    desk.consume(resource("VERIFIED"))
    release = f"SOP_SITE RELEASE job=1 request={OP} node="
    desk.consume(release + "v0002")
    assert desk.status("1")["pending"]["help"] == [old]
    desk.consume(release + "v0001")
    assert not desk.status("1")["pending"]["help"]
    desk.consume(device("QUARANTINED"))
    assert not desk.status("1")["closed"]
    desk.consume(device("NORMAL", 1))
    node = dict(
        NodeName="v0001",
        Comment="SOP2/NORMAL/0/" + T,
        State="IDLE+DRAIN",
        Reason="sop-" + T,
    )
    desk.check_devices(lambda n: node)
    assert not desk.status("1")["closed"]
    node["Reason"] = "unrelated"
    desk.check_devices(lambda n: node)
    assert desk.status("1")["closed"]
    assert desk.devices["1/" + T]["checked"] == "independent_maintenance"


@pytest.mark.parametrize("order", [0, 1])
def test_unconfirmed_review_once(tmp_path, order):
    desk = IncidentDesk(tmp_path)
    records = [help_record(request=OP), impact("unconfirmed", step="-")]
    for row in records[:: 1 if order else -1]:
        desk.consume(row)
    assert sorted(notice(desk)) == ["impact", "review"]


def test_degradation_and_pending_delivery(tmp_path):
    desk = IncidentDesk(tmp_path)
    desk.consume(impact("applied", action="reroute", step="-"))
    assert not notice(desk) and not desk.status("1")["closed"]
    desk.consume(impact(rev=2, action="reroute", rate="degraded", rc=1))
    assert desk.status("1")["pending"]["training"]
    desk.consume(impact(rev=3, action="reroute", rate="stable", step=15))
    desk.consume(impact(rev=2, action="reroute", rate="degraded", rc=1))
    assert desk.status("1")["closed"]
    sink = Mock()
    desk.deliver(sink)
    sink.assert_not_called()


def test_unverified_return_is_not_a_commit(tmp_path):
    desk = IncidentDesk(tmp_path)
    desk.consume(resource("DELIVERED") + " target=v0011")
    desk.consume(help_record("/advanced", request=OP, reason="unconfirmed_completion"))
    desk.deliver(lambda *_: "inbox")
    key = next(iter(desk.cases))
    desk.claim(key, 1, "reviewer")
    desk.confirm_end(SCOPE, "completed", "job receipts")
    token = f"SOP_SITE RETURN job=1 request={OP} node="
    desk.consume(token + "v0001")
    with pytest.raises(ValueError):
        desk.operator(key, 1, "reviewer", "resolved", "gone")
    desk.consume(token + "v0011")
    assert desk.status("1")["pending"]["help"] == [key]
    assert not desk.status("1")["pending"]["transfer"]
    assert desk.transfers["1/" + OP]["status"] == "DELIVERED"
    desk.operator(key, 1, "reviewer", "resolved", "inspected")
    assert desk.status("1")["closed"]


def test_maintenance_claim_does_not_clear_check(tmp_path):
    desk = IncidentDesk(tmp_path)
    desk.consume(device("QUARANTINED"))
    notice = dict(node="v0001", ticket=T, action="inspect_device")
    with pytest.raises(ValueError):
        desk.accept_device(dict(notice, node="v0002"), "agent")
    desk.accept_device(notice, "agent")
    desk.consume(device("CHECKING", 1))
    assert not desk.status("1")["closed"]
    assert desk.devices["1/" + T]["owner"] == "agent"
    desk.consume(device("READY"))
    assert desk.status("1")["closed"]
    with pytest.raises(ValueError):
        desk.accept_device(notice, "agent")


def test_independent_case_closure(tmp_path):
    desk = IncidentDesk(tmp_path)
    desk.consume(impact())
    key = next(iter(desk.cases))
    desk.consume(resource("DELIVERED"))
    desk.consume(device("CHECKING"))
    desk.consume(device("CHECKING").replace(T, "f" * 16).replace("v0001", "v0003"))
    assert not desk.case_status(key)["closed"]
    desk.consume(resource("VERIFIED"))
    desk.consume(f"SOP_SITE RELEASE job=1 request={OP} node=v0001")
    assert desk.case_status(key)["pending"]["device"] == ["1/" + T]
    desk.consume(device("READY"))
    assert desk.case_status(key)["closed"] and not desk.status("1")["closed"]


def test_handoff_progress_bound_to_original_request(tmp_path):
    from adapters.assistance import JobAssistance
    from types import SimpleNamespace

    reporter = JobAssistance(
        SimpleNamespace(
            job="1", binding=dict(attempt="attempt1", epoch=3), root=tmp_path
        )
    )
    hold = dict(
        reason="unconfirmed_completion", request=OP, first=dict(request=T, step=999)
    )
    reporter.handoff(hold, 24)
    assert reporter.last.progress == "unconfirmed" and reporter.last.common == 24
    reporter.handoff(dict(hold, first=dict(request=OP, step=25)), 24)
    assert reporter.last.progress == "advanced" and reporter.last.common == 25


@pytest.mark.parametrize("same", [False, True])
def test_no_native_delivery_for_replaced_help(tmp_path, same):
    desk = IncidentDesk(tmp_path)
    desk.consume(help_record("/interrupted"))
    site = Mock()
    site.fields.return_value = dict(
        JobId="1",
        Restarts="0",
        JobState="RUNNING",
        SystemComment=wire(ticket=T if same else OP),
    )
    desk.deliver(SiteInbox(site, tmp_path / "inbox"))
    n = next(v for v in desk.deliveries.values() if v["channel"] == "user")
    assert n["route"] == ("slurm" if same else "inbox")
    assert site.run.call_count == 1 + same


def test_missed_impact_needs_verified_progress(tmp_path):
    desk = IncidentDesk(tmp_path)
    desk.consume(impact("unconfirmed", step="-"))
    key = next(iter(desk.cases))
    desk.claim(key, 1, "site")
    with pytest.raises(ValueError):
        desk.operator(key, 1, "site", "resolved", "received")
    desk.consume(impact(rev=2))
    assert desk.status("1")["closed"]


def test_query_leaves_maintenance_intact(tmp_path):
    desk = IncidentDesk(tmp_path)
    desk.consume(help_record())
    path = tmp_path / "question.json"
    question = dict(case="ongoing", host="v0002")
    path.write_text(json.dumps(question))
    desk.check_progress(
        next(iter(desk.cases)), tmp_path, "v0001", lambda _: (SCOPE, ["v0001"])
    )
    assert json.loads(path.read_text()) == question


def test_new_generation_keeps_training_separate_from_device(tmp_path):
    desk = IncidentDesk(tmp_path)

    def shrink(rev, common, rate):
        return impact(rev=rev, step=common, rate=rate, action="shrink", rc=9) + "/10/-"

    desk.consume(shrink(1, 9, "pending"))
    first = next(iter(desk.cases))
    assert desk.case_status(first)["pending"]["training"] == [first]
    desk.consume(shrink(2, 10, "pending"))
    assert desk.cases[first]["caught_at"] == 10
    assert desk.status("1")["pending"]["training"] == [first]
    desk.consume(shrink(3, 30, "degraded"))
    desk.consume(device("CHECKING"))
    desk.save()
    desk = IncidentDesk(tmp_path)

    def replace(rev, step):
        return (
            impact(rev=rev, step=step, rate="stable")
            .replace(OP, "c" * 16)
            .replace("attempt1/3/", "attempt1/4/")
            .replace(f"/{130+rev}/", f"/{330+rev}/")
            + "/50/"
            + OP
        )

    desk.consume(replace(1, 40))
    assert len(desk.status("1")["pending"]["training"]) == 2
    desk.consume(replace(2, 50))
    desk.consume(replace(1, 40))
    assert len(desk.cases) == 2
    original = desk.cases[first]
    assert original["resolved_by"] == "c" * 16
    assert original["first"] == 9 and original["caught_at"] == 10
    assert original["performance"] == "degraded"
    assert not desk.status("1")["pending"]["training"]
    assert desk.status("1")["pending"]["device"] == ["1/" + T]
    assert not desk.status("1")["closed"]
    assert not desk.status("1")["pending"]["dispatch"]


def test_different_attempt_cannot_clear_old_degradation(tmp_path):
    desk = IncidentDesk(tmp_path)
    desk.consume(impact(rate="degraded", step=21) + "/20/-")
    key = next(iter(desk.cases))
    desk.consume(
        impact(rate="stable", step=41)
        .replace("attempt1", "attempt2")
        .replace(OP, "a" * 16)
        + "/40/"
        + OP
    )
    assert desk.status("1")["pending"]["training"] == [key]


def test_reroute_and_move_share_only_the_training_outcome(tmp_path, controller):
    desk = IncidentDesk(tmp_path)

    def accept(line):
        assert controller.send(line.split("record=")[1]).rc == 0
        desk.consume(line)

    accept(impact(rate="degraded", action="reroute", step=16))
    old = next(iter(desk.cases))
    move = "c" * 16

    def replacement(rev, step, rate):
        return impact(rev=rev, step=step, rate=rate).replace(OP, move) + "/62/" + OP

    accept(replacement(2, 9, "pending"))
    accept(replacement(3, 42, "stable"))
    assert old in desk.status("1")["pending"]["training"]
    assert "resolved_by" not in desk.cases[old]
    desk.consume(resource("VERIFIED").replace(OP, move))
    accept(replacement(4, 62, "stable"))
    assert desk.cases[old]["resolved_by"] == move
    assert desk.cases[old]["performance"] == "degraded"
    assert not desk.status("1")["pending"]["training"]
    assert desk.status("1")["pending"]["transfer"] == ["1/" + move]
    assert desk.case_status(old)["pending"]["transfer"] == ["1/" + move]
    desk.consume(f"SOP_SITE RELEASE job=1 request={move} node=v0001")
    assert desk.status("1")["closed"] and desk.case_status(old)["closed"]
