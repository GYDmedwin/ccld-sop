"""Reconcile a previously delivered node under the fenced Job writer lock."""

import json

from adapters.checkpoints import claim, distinct
from adapters.job_link import read
from ccld_sop.capacity import Request
from .shared import Shared


def _verified(rows, marker, req, target, source):
    """A plan or an isolated progress report is never evidence of activation."""
    key = req.request_id
    plans = [
        r["plan"]
        for r in rows
        if r["event"] == "activate" and r["plan"]["request"] == key
    ]
    proofs = [
        r["proof"]
        for r in rows
        if r["event"] == "resumed" and r.get("proof", {}).get("request") == key
    ]
    if not plans and not proofs and marker is None:
        return None
    if len(plans) != 1 or len(proofs) != 1 or not marker:
        raise ValueError("activation needs review")
    plan, proof = plans[0], proofs[0]
    hosts = plan["hosts"]
    expected = set(req.retained) - {source} | {target}
    if not (
        marker["request"] == key
        and marker.get("action") == "REPLACE"
        and marker.get("attempt") == req.attempt
        and marker.get("epoch") == req.epoch
        and marker.get("job") == req.job_id
        and marker.get("target") == hosts
        and (req.minimum or distinct(marker["original"]) == req.retained)
        and all(isinstance(i, str) and i for i in proof["instances"])
        and marker["from_step"] == plan["checkpoint"]
        and plan["job"] == req.job_id
        and plan["attempt"] == req.attempt
        and proof["epoch"] == plan["epoch"] == req.epoch + 1
        and proof["hosts"] == hosts
        and set(hosts) == expected
        and len(set(proof["instances"])) == len(proof["instances"]) == len(hosts)
        and proof["digests_checked"] is True
        and proof["first"] > proof["loaded"] == plan["checkpoint"]
    ):
        raise ValueError("inconsistent activation")
    return hosts


def reconcile_delivery(client, desk, scope, root, hosts):
    """Use only the logged request, native membership and the existing owner RPCs."""
    job, attempt, epoch = scope
    pending = desk.status(job)["pending"]["transfer"]
    if len(pending) != 1 or str(client.current_job_id) != job:
        return "review"
    event = desk.transfers[pending[0]]
    key, target, source = event["request"], event["target"], event["source"]
    rows = [
        json.loads(line) for line in (root / "capacity.jsonl").read_text().splitlines()
    ]
    (origin,) = [
        r
        for r in rows
        if r["event"] in ("move", "submit") and r["request"]["request_id"] == key
    ]
    req = Request(
        **dict(origin["request"], retained=tuple(origin["request"]["retained"]))
    )
    if (req.job_id, req.attempt, req.epoch) != tuple(scope) or (
        origin.get("source", "-") != source
        or not req.retained
        or len(distinct(req.retained)) != len(req.retained)
        or req.target != 1
        or req.minimum not in (0, 1)
        or (origin["event"] == "submit") != bool(req.minimum)
        or target in req.retained
        or (not req.minimum and source not in req.retained)
    ):
        return "review"
    marker = read(root / f"handover-{key}.json")
    decline = dict(action="withdraw" if req.minimum else "return", request=key)
    active = _verified(rows, None if marker == decline else marker, req, target, source)
    # A failed completion RPC can leave a real supervisor hold even though
    # the new writers have resumed. Keep that hold on the retired execution.
    # Only corroborated completion permits finishing the original transfer.
    if (root / "hold.json").exists():
        hold = read(root / "hold.json")
        if (
            not active
            or not hold
            or not (
                hold["action"] == "HOLD"
                and hold["reason"] == "unconfirmed_completion"
                and (hold["job"], hold["attempt"], hold["epoch"]) == tuple(scope)
                and hold["request"] == key
                and hold.get("first")
                and hold["first"]["request"] == key
                and any(
                    row["event"] == "resumed"
                    and row.get("proof", {}).get("request") == key
                    and row["proof"]["first"] == hold["first"]["step"]
                    for row in rows
                )
            )
        ):
            return "review"
    port = Shared(client, hosts, attempt, epoch)
    ch = port.channel
    ch.sent, ch.kept = key, list(req.retained)
    if req.minimum:
        port.submitted = req, origin["budget_ms"]
    else:
        port._optional = req
    status = ch.s.run("squeue", "-h", "-j", job, "-o", "%k").split(":")
    if status != [event["status"], key, target]:
        return "review"
    if not active and marker == decline and sorted(req.retained) == hosts:
        # The native shrink finished before the caller lost its response.
        if status[0] != "DELIVERED":
            return "review"
        if req.minimum:
            ch.s.run("scontrol", "update", "JobId=" + job, "Comment=SOP3:CANCEL:" + key)
        else:
            port.cancel(req)
        return "returned" if port.confirm_unused(key, req.retained) else "review"
    if hosts != sorted((*req.retained, target)):
        return "review"
    if status[0] == "DELIVERED":
        port.reconcile(req, hosts)
        if not req.minimum and not port.lookup_delivery(req):
            return "review"
        if not active:
            # Atomic, exclusive claim before shrinking. An existing execution
            # marker or a partial ledger makes the outcome unknown.
            if marker is None:
                claim(root, key, decline)
            receipt = dict(
                status="DELIVERED", request=key, new_host=target, allocation=hosts
            )
            if req.minimum:
                port.withdraw_need(req, receipt)
            else:
                port.release(req, target, list(req.retained))
                port.cancel(req)
            return "returned" if port.confirm_unused(key, req.retained) else "review"
        port.acknowledge(
            dict(
                request=key,
                mode="replace",
                failed=active.index(target),
                rank_to_host={str(i): h for i, h in enumerate(active)},
            )
        )
    elif not active or status[0] != "VERIFIED":
        return "review"
    if not req.minimum:
        port.release(req, source, list(distinct(active)))
    return "confirmed"
