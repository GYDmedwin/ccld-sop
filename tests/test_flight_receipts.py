"""Offline replay of one interrupted direction from the four-flow archive."""

import json

import pytest

from tools.replay_benefit import ARCHIVE, ingest, r, start
from adapters.flight import FlightHealth


REQUEST = "0123456789abcdef0123456789abcdef"


@pytest.fixture
def flight(tmp_path):
    source = ARCHIVE / "evidence/first/result/node-0/balance0"
    receiver = "transport-0.jsonl"
    if not (source / receiver).is_file():
        pytest.skip("requires the mixed-parallel in-flight RDMA archive")
    job = start(source, tmp_path)
    planner = job.ctx.sop_planner
    observer = planner.inbox._transport_health = FlightHealth()
    ingest(job, source, -1, 42)
    (err,) = [x for x in r.lines(tmp_path / receiver) if x["event"] == "rx_cq_error"]
    cid, seq = err["id"], err["seq"]

    # Keep the real primary-path history of every connection. In the test
    # copy, expose only the interrupted 8 -> 0 flow after the failure, and
    # delay its first delivery. Even the following frame is already visible.
    held = []
    for path in tmp_path.glob("transport-*.jsonl"):
        rows = r.lines(path)
        with path.open("w") as out:
            for row in rows:
                if row["id"] != cid and row["seq"] >= seq:
                    continue
                # The archive predates job commands. Attach a synthetic ticket
                # to this test copy only, leaving payload and sequence intact.
                if row["id"] == cid and row["seq"] == seq:
                    row["request"] = REQUEST
                if row["event"] == "delivered" and row["seq"] == seq:
                    held.append(row)
                else:
                    print(json.dumps(row), file=out)
    (delivery,) = held
    assert delivery["id"] == cid and (delivery["peer"], delivery["rank"]) == (8, 0)
    return job, planner, observer, delivery


def test_next_frame_cannot_confirm_an_undelivered_replay(flight):
    job, planner, observer, delivery = flight
    observer.expect_replay(delivery["id"], delivery["seq"], 8, 0, REQUEST)
    r.tick(job)
    assert planner.last_health["transport"] == "unconfirmed"
    assert planner.reports.last is None

    r.append(planner.root / "transport-0.jsonl", delivery)
    r.tick(job)
    assert planner.last_health["transport"] == "frames_repaired"
    assert planner.last_health["reroute_request"] == REQUEST
    result = planner.reports.last
    assert (result.operation, result.result) == (REQUEST[:16], "resumed")
    assert (result.basis, result.common) == (41, 42)


@pytest.mark.parametrize("wrong", ["connection", "sequence", "direction", "request", "no_command"])
def test_receipts_must_match_the_job_command(flight, wrong):
    job, planner, observer, delivery = flight
    cid = delivery["id"] + (wrong == "connection")
    seq = delivery["seq"] + (wrong == "sequence")
    src, dst = (0, 8) if wrong == "direction" else (8, 0)
    if wrong != "no_command":
        observer.expect_replay(cid, seq, src, dst, REQUEST)
    if wrong == "request":
        delivery["request"] = "f" * 32
    r.append(planner.root / "transport-0.jsonl", delivery)
    r.tick(job)
    assert planner.last_health["transport"] == "unconfirmed"
    assert planner.reports.last is None
    assert not (planner.root / "job-impact.jsonl").exists()
