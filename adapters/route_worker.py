"""The executor for the two-rank DP paths in the private RDMA pilot."""

import os
import time

from adapters.reroute import ask
from ccld_sop.reroute import request_id


def validate(reply, report):
    """Reject stale scope or a command targeting unrelated ranks."""
    if reply.get("request") != request_id(report) or reply.get("action") != "REROUTE":
        return None
    rows = report["ranks"]
    expected = [[i, row[2]] for i, row in enumerate(rows) if row[3]]
    if not expected or reply.get("pairs") != expected:
        return None
    return {i for pair in expected for i in pair}


def execute(plugin, control, root, rank, peer, after, start, mark):
    """Use the existing CPU control group only at an exceptional boundary."""
    import torch
    import torch.distributed as dist

    clock = time.monotonic_ns
    errors = plugin.private_boundary(0)
    ready = plugin.private_job_ready() == 1
    # Negative control drops a capability witness, never sets a planner action.
    trial = os.getenv("SOP_GATE_TRIAL", "")
    if trial.startswith("deny") and errors:
        ready = None
    legacy = trial.startswith("legacy") and os.getenv("CCLD_SOP_LEGACY_REROUTE") == "1"
    witness = [os.environ["CCLD_SOP_INSTANCE"], after, peer, errors, ready]
    rows = [None] * dist.get_world_size(group=control)
    observation_done = clock()
    dist.all_gather_object(rows, errors if legacy else witness, group=control)
    collected = clock()
    if legacy:
        target = bool(errors or rows[peer])
        job_returned = authorized = collected
        action, request = "LEGACY", ""
    else:
        report = dict(
            job="mixed",
            attempt=os.environ["CCLD_SOP_ATTEMPT"],
            epoch=int(os.environ["CCLD_SOP_EPOCH"]),
            after=after,
            ranks=rows,
        )
        command = [ask(root, report) if rank == 0 else None]
        job_returned = clock()
        dist.broadcast_object_list(command, src=0, group=control)
        reply = command[0]
        targets = validate(reply, report)
        authorized = clock()
        request = reply.get("request", "")
        action = "REROUTE" if targets else "WAIT"
        target = bool(targets and rank in targets)
    ok = action != "WAIT"
    if target:
        result = (
            plugin.private_boundary(2)
            if legacy
            else plugin.private_job_reroute(errors, peer)
        )
        ok = result >= 0 and result == errors
    # No rank starts the next update if even one endpoint rejected execution.
    vote = torch.tensor([int(ok)], dtype=torch.int32, device="cpu")
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=control)
    applied = clock()
    mark(
        "boundary",
        qp_errors=errors,
        action=action,
        request=request,
        boundary_start=start,
        observation_done=observation_done,
        collected=collected,
        job_returned=job_returned,
        authorized=authorized,
        applied=applied,
        target=target,
        succeeded=bool(vote.item()),
    )
    if vote.item():
        return True
    if (
        action == "WAIT"
        and trial.startswith(("deny", "hold"))
        and reply.get("action") == "WAIT"
        and request == request_id(report)
    ):
        return False  # Only the explicit negative-control trial ends here.
    raise RuntimeError("communication intervention not confirmed")
