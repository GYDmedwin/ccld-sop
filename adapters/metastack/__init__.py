"""Private FrontEnd adapter. No controller imports in the decision library."""

import re
from ccld_sop.capacity import Quote


class MetaStack:
    requires_executor = True
    supports_impacts = True
    supports_assistance = True
    devices_per_host = 8  # Homogeneous whole-node pilot, as in the Slurm channel.

    def __init__(self, slurm_mgr, hosts, attempt, epoch):
        self.channel = slurm_mgr.recovery_channel(list(hosts))
        self.submitted = None
        self.scope = (str(slurm_mgr.current_job_id), attempt, epoch)

    def _check(self, req):
        if (
            (req.job_id, req.attempt, req.epoch) != self.scope
            or req.target != 1
            or not re.fullmatch("[0-9a-f]{16}", req.request_id)
        ):
            raise ValueError("unsupported request or stale generation")
        return self.channel.verify(req.retained)

    def _post(self, op, req, state, budget):
        # Include the native allocation string so a concurrent resize invalidates
        # a request even when the replacement has exactly the same node count.
        msg = f"SOP3:{op}:{req.request_id}:{budget}:{state['NodeList']}"
        self.channel.s.run(
            "scontrol", "update", "JobId=" + req.job_id, "Comment=" + msg
        )

    device_reviews = True

    def refer(self, name, owned, ticket, finding=None):
        from .health import refer

        return refer(self.channel, name, owned, ticket, finding)

    def restriction(self, name, ticket):
        """Only a live ticket on this job's allocation may trigger re-evaluation."""
        from .health import _node, _read, _targets
        ok, hosts = self.channel.cm.get_job_nodes(verbose=False)
        if not ok or name not in hosts:
            return None
        self.channel.verify(hosts)
        node = _node(self.channel.s, name)
        status = _read(node, ticket)
        if status and status[0] in ("CHECKING", "IN_USE", "VERIFIED"):
            return _targets(node)
        return None

    def disposition(self, name, ticket):
        from .health import disposition

        return disposition(self.channel.s, name, ticket)

    def quote(self, request):
        if request.minimum or self.channel.sent:
            raise ValueError("quote requires an idle mailbox")
        self._post("ASK", request, self._check(request), 0)
        reply = self.channel.s.run("squeue", "-h", "-j", request.job_id, "-o", "%k")
        words = reply.split(":")
        if len(words) != 4 or words[:2] != ["QUOTE", request.request_id]:
            raise ValueError("stale quote")
        self._check(request)
        if words[2:] == ["none", "unknown"]:
            return Quote(request, None, None)
        if not re.fullmatch(r"v[0-9]{4}", words[2]) or not words[3].isdecimal():
            raise ValueError("invalid controller quote")
        return Quote(request, words[2], int(words[3]) / 1000)

    def submit(self, request, budget_ms):
        if self.submitted == (request, budget_ms):
            # Repeated local notification. The existing request remains outstanding.
            return
        if request.minimum != 1 or self.channel.sent or not 0 < budget_ms <= 120000:
            raise ValueError("one mandatory request per execution")
        state = self._check(request)
        self.channel.kept = list(request.retained)
        self._post("NEED", request, state, budget_ms)
        self.channel.sent = request.request_id
        self.submitted = (request, budget_ms)

    def readback(self):
        return self.channel.readback()

    def _return(self, req, host, keep):
        """Only shrink the verified allocation. Re-admission remains site-owned."""
        if (
            self.channel.sent != req.request_id
            or not host
            or host in keep
            or len(set(keep)) != len(keep)
            or not keep
        ):
            raise ValueError("invalid return")
        self.reconcile(req, [*keep, host])
        s = self.channel.s
        node = s.fields(s.run("scontrol", "-o", "show", "node", host))
        if node.get("Comment") != "SOP2/IN_USE/" + req.job_id:
            raise ValueError("node is not held for return")
        s.run("scontrol", "update", "JobId=" + req.job_id, "NodeList=" + ",".join(keep))
        return self.channel.verify(keep)

    def withdraw_need(self, req, receipt):
        """Cancel an unstarted minimum request without initiating a transfer."""
        ch = self.channel
        if (
            not self.submitted
            or self.submitted[0] != req
            or not req.minimum
            or ch.sent != req.request_id
            or (req.job_id, req.attempt, req.epoch) != self.scope
        ):
            raise ValueError("foreign minimum request")

        def status():
            words = ch.s.run("squeue", "-h", "-j", req.job_id, "-o", "%k").split(":")
            if len(words) != 3 or words[1] != req.request_id:
                raise ValueError("unknown request")
            return words[0], words[2]

        stage, slot = status()
        if receipt is not None:
            if (
                stage != "DELIVERED"
                or receipt.get("status") != stage
                or receipt.get("request") != req.request_id
                or receipt.get("new_host") != slot
                or sorted(receipt.get("allocation", ()))
                != sorted((*req.retained, slot))
            ):
                raise ValueError("unverified delivery")
            self._return(req, slot, req.retained)
        elif stage not in ("QUEUED", "OFFER", "NO_CAPACITY"):
            raise ValueError("unconfirmed assignment")
        if stage != "NO_CAPACITY":
            ch.s.run(
                "scontrol",
                "update",
                "JobId=" + req.job_id,
                "Comment=SOP3:CANCEL:" + req.request_id,
            )
        if status()[0] != "NO_CAPACITY":
            raise RuntimeError("withdrawal not confirmed")
        ch.sent = self.submitted = None

    def confirm_unused(self, request, retained):
        """Re-read the original reply without claiming a grant or cancelling."""
        ch = self.channel
        if ch.sent not in (None, request) or (
            self.submitted and self.submitted[0].request_id != request
        ):
            return False
        reply = ch.s.run("squeue", "-h", "-j", self.scope[0], "-o", "%k").split(":")
        if len(reply) != 3 or reply[:2] != ["NO_CAPACITY", request]:
            return False
        ch.verify(retained)
        ch.sent = self.submitted = None
        return True

    def reconcile(self, request, allocation):
        """Read the original allocation without issuing another claim."""
        if (request.job_id, request.attempt, request.epoch) != self.scope:
            raise ValueError("stale allocation")
        if self.channel.sent and self.channel.sent != request.request_id:
            raise ValueError("foreign request")
        state = self.channel.verify(allocation)
        return {
            k: state[k]
            for k in ("JobId", "JobState", "NodeList", "StartTime", "Restarts")
        }

    def acknowledge(self, plan):
        return self.channel.acknowledge(plan)

    def _advisory(self, kind, row, payload):
        """Owner RPC, with no interaction with the ASK/NEED/MOVE mailbox."""
        job, attempt, epoch = self.scope
        if (row.attempt, row.epoch) != (attempt, epoch) or self.channel.job != job:
            raise ValueError("foreign operation report")
        # No host-list precondition. A verified switch may coincide with a
        # concurrent resize. The controller checks ownership and generation.
        fields = (attempt, epoch, row.revision, row.observed_ns, *payload)
        parts = ["-" if v is None else str(v) for v in fields]
        if not all(re.fullmatch(r"[a-zA-Z0-9_.:-]{1,96}", v) for v in parts):
            raise ValueError("invalid operation report")
        self.channel.s.run(
            "scontrol",
            "update",
            "JobId=" + job,
            f"Comment=SOP3:{kind}:" + "/".join(parts),
        )

    def report_impact(self, row):
        self._advisory(
            "IMPACT",
            row,
            (
                row.operation,
                row.action,
                row.result,
                row.basis,
                row.common,
                row.performance,
                row.loss_bp,
                row.rail,
                row.check,
                *((row.high_water, row.previous) if row.high_water is not None else ()),
            ),
        )

    def report_assistance(self, row):
        self._advisory(
            "HELP",
            row,
            (
                row.ticket,
                row.state,
                row.reason,
                row.common,
                row.request,
                *((row.progress,) if row.progress != "unconfirmed" else ()),
            ),
        )
