"""Counterexamples for the in-flight replay evidence checker."""

import json

import pytest

from ccld_sop.reroute import request_id
from experiments.job_gate.flight_score import authorization, receipts


def write(path, name, row):
    (path / name).write_text(json.dumps(row) + "\n")


@pytest.fixture
def exchange(tmp_path):
    scope = dict(job="mixed", attempt="5.7.9", epoch=0)
    write(tmp_path, "manifest.json", scope)
    witness = dict(seq=1285, posted=1287, completed=1284, tag=7)
    report = dict(
        **scope,
        **witness,
        kind="inflight",
        ready=True,
        status=5,
        src=8,
        dst=0,
        cid=123,
        instance="rx",
        pid=100,
    )
    command = dict(
        report=report,
        action="REPLAY",
        request=request_id(report),
        reason="replay_available",
        planner_pid=200,
        received_ns=121,
        decided_ns=125,
        decision_ns=3,
        progress=39,
    )
    write(tmp_path, "reroute.jsonl", command)
    workers = {i: dict(instance="rx" if i == 0 else "other", pid=100 + i) for i in range(16)}
    # The sender's clock is intentionally earlier than the receiver's.
    frame = dict(
        partial_write=dict(mono=14, bytes=2),
        job_permit=dict(mono=15, request=command["request"]),
        replay=dict(mono=16, bytes=4, lane=1, hca=1),
        inject=dict(mono=102),
        rx_cq_error=dict(**witness, id=123, mono=115, bytes=4, lane=0, backup_bytes=0, status=5),
        flush_seen=dict(mono=116, status=5),
        job_request=dict(**witness, mono=120, id=123),
        job_approved=dict(mono=130, request=command["request"]),
        repost=dict(mono=132),
    )
    for rank, start, kind in ((8, 10, "acked"), (0, 100, "delivered")):
        frame[kind] = dict(
            mono=start + 40, seq=1285, completed=1285, bytes=4, backup_bytes=4, hca=1, lane=1
        )
        with (tmp_path / f"collective-{rank}.jsonl").open("w") as log:
            for seq in range(1, 42):
                print(json.dumps(dict(seq=seq, start=start, end=start + 50)), file=log)
    for kind in ("repost", "replay", "acked", "delivered"):
        frame[kind]["request"] = command["request"]
    write(
        tmp_path,
        "job-impact.jsonl",
        dict(
            **scope,
            action="reroute",
            basis=41,
            rail=0,
            result="resumed",
            common=42,
            operation=command["request"][:16],
        ),
    )
    repair = dict(connection=123, sequence=1285, src=8, dst=0, step=41, size=4)
    write(
        tmp_path,
        "cm-history.jsonl",
        dict(
            transport="frames_repaired",
            repairs=[repair],
            affected_dp=[[0, 8]],
            reroute_request=command["request"],
        ),
    )
    return frame, workers


def test_sender_and_receiver_do_not_share_a_clock(tmp_path, exchange):
    frame, starts = exchange
    command = authorization(tmp_path, "job", frame, starts)
    assert receipts(tmp_path, frame, command) == 42


@pytest.mark.parametrize(
    "event,change",
    [
        ("job_permit", dict(request="stale")),
        ("job_approved", dict(mono=124)),
        ("job_request", dict(seq=1286)),
        ("replay", dict(request="old")),
        ("repost", dict(mono=129)),
        ("replay", dict(mono=14)),
        ("partial_write", dict(bytes=4)),
        ("delivered", dict(bytes=2)),
        ("acked", dict(mono=62)),
    ],
)
def test_reject_false_replay_evidence(tmp_path, exchange, event, change):
    frame, starts = exchange
    frame[event].update(change)
    with pytest.raises(AssertionError):
        command = authorization(tmp_path, "job", frame, starts)
        receipts(tmp_path, frame, command)
