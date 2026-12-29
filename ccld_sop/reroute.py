"""Decision at a drained communication boundary. No collective or device calls."""

import hashlib
import json


def request_id(report):
    """Bind the command to this execution, boundary and exact set of witnesses."""
    data = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()[:32]


def decide_reroute(report, *, job, binding, view, busy):
    """The worker proposes a capability. Only the job chooses the affected pairs.

    One exceptional vote per rank, in rank order. The synchronized votes may be
    ahead of the periodic step reader, but must agree with its known progress.
    """

    def wait(reason):
        return dict(action="WAIT", reason=reason, pairs=[])

    if (
        report.get("job") != job
        or type(report.get("epoch")) is not int
        or any(report.get(k) != v for k, v in binding.items())
    ):
        return wait("foreign_execution")
    if busy:
        return wait("job_action_pending")
    steps = view.steps
    if (
        view.exits
        or view.pending
        or not steps
        or steps.issue
        or view.unavailable
        & {
            "instance_conflict",
            "stream_read",
            "malformed_event",
            "coverage_gap",
            "load_order",
        }
    ):
        return wait("unconfirmed_job_state")
    at, rows = report.get("after"), report.get("ranks")
    if (
        type(at) is not int
        or at < 1
        or not isinstance(rows, list)
        or len(rows) != view.world
        or not steps.updated
        or steps.updated > at
        or any(i > at for i in steps.rows)
    ):
        return wait("stale_or_incomplete_boundary")
    failed = []
    for rank, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != 5:
            return wait("invalid_witness")
        instance, update, peer, errors, ready = row
        proc = view.instances.get(rank)
        if (
            not proc
            or not instance
            or proc["instance"] != instance
            or type(update) is not int
            or update != at
        ):
            return wait("stale_worker_or_progress")
        if (
            type(peer) is not int
            or not 0 <= peer < view.world
            or peer == rank
            or ("DP", tuple(sorted((rank, peer)))) not in view.groups
            or type(errors) is not int
            or errors not in (0, 2)
        ):
            return wait("unverified_connection")
        if errors:
            failed.append(rank)
    if not failed:
        return wait("no_failed_pair")
    pairs = []
    for rank in failed:
        peer = rows[rank][2]
        if rows[peer][2] != rank or rows[peer][3] != 0:
            return wait("inconsistent_pair")
        if rows[rank][4] is not True or rows[peer][4] is not True:
            return wait("missing_safe_path")
        pairs.append([rank, peer])
    return dict(action="REROUTE", reason="drained_pair_available", pairs=pairs)


def decide_replay(report, *, job, binding, view, busy, health):
    """Authorize a single unfinished receive, without waiting for the next update."""

    def wait(reason):
        return dict(action="WAIT", reason=reason)

    if (
        report.get("job") != job
        or report.get("kind") != "inflight"
        or type(report.get("epoch")) is not int
        or any(report.get(k) != v for k, v in binding.items())
    ):
        return wait("foreign_execution")
    if busy:
        return wait("job_action_pending")
    if (
        view.exits
        or view.pending
        or not view.steps
        or view.steps.issue
        or not view.steps.updated
        or not health
        or health.invalid
        or getattr(health, "legacy", True)
        or health.expected
        or view.unavailable
        & {"instance_conflict", "stream_read", "malformed_event", "coverage_gap", "load_order"}
    ):
        return wait("unconfirmed_job_state")
    if any(
        type(report.get(k)) is not int
        for k in ("src", "dst", "cid", "seq", "posted", "completed", "pid", "tag", "status")
    ):
        return wait("invalid_witness")
    src, dst, cid, seq = (report[k] for k in ("src", "dst", "cid", "seq"))
    if (
        ("DP", tuple(sorted((src, dst)))) not in view.groups
        or src == dst
        or not 0 < cid < 2**64
        or not 0 < seq < 2**64
        or not -(2**31) <= report["tag"] < 2**31
        or report["completed"] + 1 != seq
        or report["posted"] < seq
        or report["status"] != 5
    ):
        return wait("unverified_connection")
    for rank, peer in ((src, dst), (dst, src)):
        proc = view.instances.get(rank)
        edge = health.edges.get((cid, rank))
        cursor = health.cursor.get((cid, rank))
        if (
            not proc
            or not edge
            or edge["event"] != "both_rts"
            or edge["peer"] != peer
            or edge["pid"] != proc["pid"]
            or edge["tx"] != int(rank == src)
            or (cursor and (cursor["completed"] >= seq or cursor["backup_bytes"]))
            or (
                rank == dst
                and (proc["instance"] != report.get("instance") or proc["pid"] != report["pid"])
            )
        ):
            return wait("unverified_connection")
    if report.get("ready") is not True:
        return wait("missing_safe_path")
    return dict(action="REPLAY", reason="replay_available")
