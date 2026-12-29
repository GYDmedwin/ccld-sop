from concurrent.futures import Future, wait
import subprocess
import time
from unittest.mock import Mock

import pytest
from tests.test_cm import task, append, update
from tests.test_sharing import session, submit, healthy, positive, keep
from tests.test_operations import native, Nodes
from tests.test_runtime import rdma_event
from adapters.metastack.incidents import IncidentDesk
from adapters.metastack.late import LateEvidence

SCOPE = ("train", "attempt1", 3)
KEY = "train/attempt1/3/IMPACT/aa"


def lookup(job):
    return SCOPE, ["a", "b"]


def test_original_and_independent_reply_lost(session):
    session.port.supports_delivery_lookup = True
    req = submit(session)
    reply = dict(
        status="DELIVERED",
        new_host="v0006",
        request=req.request_id,
        allocation=[*req.retained, "v0006"],
    )
    session.port.lookup_delivery.side_effect = [TimeoutError(), reply]
    primary = session.receiving = Future()
    primary.set_exception(TimeoutError())
    session.poll()
    assert not wait([session.lookup], timeout=1).not_done
    session.poll()
    assert session.lost_reply == primary and session.move == req and not session.grant
    assert not session.hold and not session.port.cancel.called
    session.evaluate(healthy, keep, dict(positive(), from_step=73))
    session.lookup.result(timeout=1)
    session.poll()
    assert session.grant == reply and session.receiving is None
    assert (
        session.port.move.call_count == 1
        and session.port.lookup_delivery.call_count == 2
    )
    session.port.readback.assert_not_called()
    session.port.acknowledge.assert_not_called()


def test_unsupported_reconciliation(session):
    submit(session)
    session.receiving = Future()
    session.receiving.set_exception(TimeoutError())
    with pytest.raises(TimeoutError):
        session.poll()


def registered(root):
    desk = IncidentDesk(root / "desk")
    desk.cases[KEY] = dict(
        job="train",
        attempt="attempt1",
        epoch=3,
        id="aa",
        kind="IMPACT",
        result="resumed",
        performance="stable",
    )
    src = LateEvidence(desk, SCOPE, root)
    src.register(lookup)
    return src


def test_history_and_identity(task, tmp_path):
    update(task, 1)
    before = time.time_ns()
    src = registered(tmp_path)
    valid = rdma_event()
    with pytest.raises(ValueError):
        src.seal(lambda j: (SCOPE, ["b"]), KEY)
    src.seal(lookup, KEY)
    with pytest.raises(ValueError):
        src.seal(lookup, KEY)
    src.desk.confirm_end(SCOPE, "completed", {"done": True})
    assert src.desk.case_status(KEY)["closed"]
    for i, change in enumerate(
        [
            dict(observed_ns=before),
            dict(epoch=4),
            dict(attempt="old"),
            dict(job="other"),
            dict(pid=501),
            dict(instance="old"),
            dict(observed_ns=time.time_ns()),
            {},
            {},
        ]
    ):
        append(tmp_path / "rdma-1.jsonl", dict(valid, id=i, **change))
    findings = src.collect()
    assert len(findings) == 1
    (key,) = findings
    assert findings[key]["host"] == "b"
    assert findings[key]["observation"]["observed_ns"] == valid["observed_ns"]
    again = LateEvidence(IncidentDesk(tmp_path / "desk"), SCOPE, tmp_path)
    assert again.collect() == findings
    assert again.desk.case_status(KEY)["pending"]["device"] == [key]
    with pytest.raises(ValueError):
        again.refer(Mock(), key, holder=(SCOPE, tmp_path, lookup))
    with pytest.raises(ValueError):
        LateEvidence(again.desk, SCOPE, tmp_path / "wrong").collect()


def test_late_site_notice_checks_live_owner_and_ticket(native):
    with subprocess.Popen(
        [native, "review"], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as child:
        try:
            nodes = Nodes(child)
            base = "SOP2:LATE:77:{}:aaaaaaaaaaaaaaaa/port_error/ib0:1/123"
            for owner in (0, 77, 2):
                with pytest.raises(ValueError):
                    nodes.send(base.format(owner))
            current = nodes.send(base.format(1))["Comment"]
            assert "CHECKING" in current
            assert current == nodes.send(base.format(1))["Comment"]
            stamp = current.split("/")[2]
            with pytest.raises(ValueError):
                nodes.send(f"SOP2:RESULT:{stamp}:COVERED")
            nodes.send("release")
            with pytest.raises(ValueError):
                nodes.send(base.format(1))
            assert "/NORMAL/" in nodes.send(f"SOP2:RESULT:{stamp}:COVERED")["Comment"]
            new = nodes.send(base.replace("aaaa", "bbbb").format(0))["Comment"]
            assert new.split("/")[2] != stamp
            with pytest.raises(ValueError):
                nodes.send(f"SOP2:RESULT:{stamp}:COVERED")
        finally:
            child.stdin.close()


@pytest.mark.parametrize("unused", [True, False])
def test_lost_decline_requires_original_allocation(session, unused):
    session.port.supports_delivery_lookup = True
    req = submit(session)
    session.port.lookup_delivery.return_value = None
    session.port.confirm_unused.return_value = unused
    session.receiving = Future()
    session.receiving.set_exception(TimeoutError())
    session.poll()
    session.lookup.result(timeout=2)
    session.poll()
    assert (session.move is None) == unused
    session.port.confirm_unused.assert_called_once_with(req.request_id, req.retained)
    session.port.cancel.assert_not_called()
    session.port.readback.assert_not_called()


def test_referral_pending_when_old_writer_exited(task, tmp_path):
    from tests.test_cm import put

    src = registered(tmp_path)
    finding = dict(kind="device_missing", device="gpu3", observed_ns=time.time_ns())
    put(
        tmp_path / "cm-status.json",
        dict(
            attempt="attempt1",
            epoch=3,
            node_review=dict(referrals={"b": dict(pending=[finding])}),
        ),
    )
    src.seal(lookup, KEY)
    (key,) = src.collect()
    assert not src.desk.case_status(KEY)["closed"]
    assert src.record["findings"][key]["observation"] == finding
    with pytest.raises(ValueError, match="missing release"):
        src.route(Mock(), {})
    with pytest.raises(ValueError, match="ambiguous"):
        src.route(
            Mock(),
            {
                SCOPE: (tmp_path, lookup),
                ("other", "train", 2): (
                    tmp_path,
                    lambda job: (("other", "train", 2), ["a"]),
                ),
            },
        )


def test_site_log_lags_lost_receipt(task, tmp_path):
    from tests.test_cm import put
    from adapters.metastack.watch import JobWatch

    watch = JobWatch(IncidentDesk(tmp_path / "desk"), SCOPE, tmp_path, lookup)
    put(
        tmp_path / "job-link.json",
        dict(scope=SCOPE, boot="old", observed_ns=1, common=0, active=True),
    )
    append(tmp_path / "capacity.jsonl", dict(event="delivery_lost", request="ff"))
    assert watch.poll() == "site" and not watch.record["offer"]["ready"]
    watch.desk.transfers["train/ff"] = dict(
        job="train", request="ff", status="DELIVERED"
    )
    assert watch.poll() == "site" and not watch.record["offer"]["ready"]
    watch.desk.transfers["train/ff"]["status"] = "NO_CAPACITY"
    assert watch.poll() == "site" and watch.record["offer"]["ready"]


@pytest.mark.parametrize(
    "mismatch",
    [
        {"job": "other"},
        {"epoch": 4},
        {"reason": "handoff_unknown"},
        {"request": "unrelated"},
        {"first": {"request": "aa", "step": 24}},
    ],
)
def test_hold_without_matching_commit_cannot_touch_allocation(tmp_path, mismatch):
    from tests.test_cm import put
    from adapters.metastack.reconcile import reconcile_delivery

    desk = IncidentDesk(tmp_path / "desk")
    desk.transfers["train/aa"] = dict(
        job="train", request="aa", source="b", target="c", status="DELIVERED"
    )
    req = dict(
        job_id="train",
        attempt="attempt1",
        epoch=3,
        request_id="aa",
        update=41,
        minimum=0,
        target=1,
        retained=["a", "b"],
    )
    log = tmp_path / "capacity.jsonl"
    append(log, dict(event="move", source="b", request=req))
    put(
        tmp_path / "handover-aa.json",
        dict(
            job="train",
            request="aa",
            action="REPLACE",
            attempt="attempt1",
            epoch=3,
            original=["a", "b"],
            target=["a", "c"],
            from_step=24,
        ),
    )
    append(
        log,
        dict(
            event="activate",
            plan=dict(
                job="train",
                attempt="attempt1",
                request="aa",
                epoch=4,
                hosts=["a", "c"],
                checkpoint=24,
            ),
        ),
    )
    append(
        log,
        dict(
            event="resumed",
            proof=dict(
                request="aa",
                epoch=4,
                hosts=["a", "c"],
                instances=["n1", "n2"],
                digests_checked=True,
                loaded=24,
                first=25,
            ),
        ),
    )
    hold = dict(
        job="train",
        attempt="attempt1",
        epoch=3,
        action="HOLD",
        request="aa",
        reason="unconfirmed_completion",
        first=dict(request="aa", step=25),
    )
    put(tmp_path / "hold.json", dict(hold, **mismatch))
    client = Mock(current_job_id="train")
    assert (
        reconcile_delivery(client, desk, SCOPE, tmp_path, ["a", "b", "c"]) == "review"
    )
    client.recovery_channel.assert_not_called()
