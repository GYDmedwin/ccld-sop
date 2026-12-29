"""CM extension for a running task that can complete without a grant."""

from copy import deepcopy
from dataclasses import asdict
import secrets
import subprocess

from ccld_sop.capacity import Request
from ccld_sop.opportunity import SharedCapacity, Work
from ccld_sop.policy import Action, Plan
from .coordination import Coordination
from .checkpoints import claim, distinct


_UNUSED = object()


class Sharing(Coordination):
    def __init__(
        self, planner, port: SharedCapacity, job_id, *, profile, budget_ms, dual=False
    ):
        super().__init__(planner, port, job_id, budget_ms=budget_ms, profile=profile)
        self.dual = dual
        self.move = self.source = self.stage = self.priced = None
        self.grant = None
        self.approval = None

    receiving = lost_reply = None
    lookup = lookup_key = None
    elastic_return = None

    def bind_return(self, layout, durations):
        """Attach a new live group, without inheriting a previous request."""
        if (not self.checkpoints or self.planner.executor or self.move or self.activated
            or self.elastic_return or not self.dual
            or self.profile.get("bottleneck_host") != layout.source
            or self.planner.inbox.binding != dict(attempt=layout.attempt, epoch=layout.epoch)):
            raise ValueError("unbound return layout")
        self.elastic_return = layout
        self.durations = durations

    def _authorized_target(self, approval):
        target = self.grant["new_host"]
        if self.elastic_return:
            hosts, command, _ = self.elastic_return.partition(self.planner, target, approval["from_step"])
            return list(hosts) == approval["target"] and command == approval.get("partition")
        return "partition" not in approval and approval["target"] == [
            target if h == self.source else h for h in approval["original"]
        ]

    def price_delay(self, quote):
        # A valid unknown ETA can still be priced conditionally at dispatch.
        # No host, lease or delivery is inferred. Failed/stale ASK never gets here.
        if quote.ready_in_s is None:
            self.record("conditional", request=quote.request.request_id)
            return 0
        return quote.ready_in_s

    @staticmethod
    def _evidence_key(benefit):
        b = benefit or {}
        return (b.get("window") or [None])[-1], b.get("from_step"), b.get("verdict")

    def _read_original(self, request, lost):
        receipt = self.port.lookup_delivery(request)
        if receipt is None and lost:
            # A missing reply can also hide a declined grant. Verify the
            # original retained set before retiring the request locally.
            confirm = getattr(self.port, "confirm_unused", None)
            if confirm and confirm(request.request_id, request.retained) is True:
                return _UNUSED
        return receipt

    def _check_delivery(self, benefit):
        # Reuse the events that normally refresh or withdraw a bid. Never
        # repeat the claim, renew the lease or poll once per training step.
        key = self._evidence_key(benefit)
        if (
            self.lookup is None
            and key != self.lookup_key
            and getattr(self.port, "supports_delivery_lookup", False) is True
        ):
            self.lookup_key = key
            self.lookup = self.queue.submit(self._read_original, self.move, self.lost_reply is not None)

    def poll(self):
        if self.hold or self.activated:
            return
        if not self.move:
            return super().poll()
        if self.receiving is not None:
            # Do not race a native claim with a refresh or cancellation.
            # The planner keeps consuming evidence until the receipt arrives.
            if self.lookup is not None and self.lookup.done():
                lookup, self.lookup = self.lookup, None
                try:
                    receipt = lookup.result()
                except (RuntimeError, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                    # An unavailable second read does not cancel a live claim.
                    self.record(
                        "lookup_failed",
                        request=self.move.request_id,
                        error=type(exc).__name__,
                    )
                else:
                    if receipt is not None:
                        if self.lost_reply is not None and receipt is _UNUSED:
                            self.record("cancel", request=self.move.request_id, reason="verified_unused")
                            self.receiving = self.lost_reply = None
                            self.move = self.stage = self.source = self.priced = None
                            return
                        if (
                            not isinstance(receipt, dict)
                            or receipt.get("status") != "DELIVERED"
                        ):
                            raise ValueError("unverified lookup")
                        self._receive(receipt, checked=True)
                        return
            if self.receiving.done() and self.receiving is not self.lost_reply:
                try:
                    receipt = self.receiving.result()
                except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                    if getattr(self.port, "supports_delivery_lookup", False) is not True:
                        raise
                    # The RPC may already have committed. Keep the same claim
                    # outstanding and use the normal read-only evidence path.
                    self.lost_reply = self.receiving
                    self.record("delivery_lost", request=self.move.request_id,
                                error=type(exc).__name__)
                    if self.lookup is None:
                        self.lookup = self.queue.submit(self._read_original, self.move, self.lost_reply is not None)
                    return
                self._receive(receipt)
            return
        if not self.grant:
            self.stage = self.port.status(self.move)

    def _receive(self, receipt, *, checked=False):
        if (
            not isinstance(receipt, dict)
            or receipt.get("request") != self.move.request_id
        ):
            raise ValueError("missing or foreign delivery")
        # The first confirmed receipt wins. Neither future executes any
        # handover itself, so a late duplicate cannot activate a second time.
        if self.lookup is not None:
            self.lookup.cancel()
            self.lookup = None
        self.lost_reply = None
        if receipt.get("status") == "NO_CAPACITY":
            self.receiving = None
            self.cancel("offer_expired")
            return
        host = receipt.get("new_host")
        if (
            receipt.get("status") != "DELIVERED"
            or not isinstance(host, str)
            or not isinstance(receipt.get("allocation"), (list,tuple))
            or not all(isinstance(h, str) for h in receipt["allocation"])
            or not host
            or host in self.move.retained
            or sorted(receipt["allocation"])
            != sorted((*self.move.retained, host))
        ):
            raise ValueError("unexpected placement")
        self.receiving = None
        self.grant = receipt
        self.planner.refresh = True
        self.record(
            "move_delivery", receipt=receipt, **({"checked": True} if checked else {})
        )

    def ask(self, facts, report):
        if not self.move:
            return super().ask(facts, report)
        # Do not attach a delivered host to another execution or changed source.
        if self.dual and (
            self.planner.inbox.binding
            != dict(attempt=self.move.attempt, epoch=self.move.epoch)
            or self.move.retained != distinct(facts.hosts)
            or self.profile.get("bottleneck_host") != self.source
            or facts.common_update < self.move.update
        ):
            return None
        # A queued expression of interest can be re-priced at any common update.
        # Only a native grant may enter the existing Q2 placement checks.
        offer = dict(
            self.profile,
            **self.planner.inbox.binding,
            job=self.planner.manager.job_name,
            update=facts.common_update,
            ready_in_s=0,
            bottleneck_host=self.source,
            candidate=None,
        )
        if self.grant:
            offer["candidate"] = self.grant["new_host"]
        else:
            offer["quote_id"] = self.move.request_id
        return offer

    def cancel(self, reason):
        if not self.move or self.grant or self.receiving is not None:
            return
        why = self.port.cancel(self.move)
        self.record(
            "cancel", request=self.move.request_id, reason=reason,
            **({"site_reason": why} if isinstance(why, str) else {}),
        )
        self.move = self.stage = self.source = self.priced = None

    def evaluate(self, facts, plan, benefit):
        self.approval = None
        if self.hold:
            return super().evaluate(facts, plan, benefit)
        if self.activated:
            return
        changing = plan.action not in (Action.CONTINUE, Action.WAIT)
        if self.receiving is not None:
            # A second failure may make a restart feasible before an earlier
            # optional delivery returns. Do not start it on unknown placement.
            self._check_delivery(benefit)
            if changing:
                return Plan(Action.WAIT, "pending_delivery")
            return
        if self.grant:
            # A grant is insufficient if evidence or benefit has changed.
            if not benefit or benefit["verdict"] != "replace":
                claim(
                    self.planner.root,
                    self.move.request_id,
                    {"action": "return", "request": self.move.request_id},
                )
                self.record(
                    "abandon",
                    request=self.move.request_id,
                    reason=plan.reason,
                    **({"benefit": benefit} if self.elastic_return else {}),
                    kept=self.port.release(
                        self.move, self.grant["new_host"], list(self.move.retained)
                    ),
                )
                self.grant = None
                self.cancel("declined_after_delivery")
                self.planner.refresh = True
                if changing:
                    return Plan(Action.WAIT, "recheck_after_return")
            else:
                req = self.move
                self.approval = dict(
                    job=self.planner.manager.job_name,
                    attempt=req.attempt,
                    epoch=req.epoch,
                    request=req.request_id,
                    action=plan.action,
                    reason=plan.reason,
                    scope=plan.scope,
                    original=list(facts.hosts),
                    target=list(plan.target),
                    from_step=plan.from_step,
                )
                if self.elastic_return:
                    self.approval["partition"] = deepcopy(plan.partition)
                self.record("approved", request=self.move.request_id, benefit=benefit)
            return
        p = self.planner
        source = self.profile.get("bottleneck_host")
        ok = (
            plan.action == Action.CONTINUE
            and (self.checkpoints or len(distinct(facts.hosts)) == len(facts.hosts))
            and benefit
            and benefit["verdict"] == "optional_gain"
            and source in facts.hosts
            and self.stage != "NO_CAPACITY"
        )
        if self.move:
            b = p.inbox.binding
            if (
                not ok
                or self.move.retained != tuple(dict.fromkeys(facts.hosts))
                or source != self.source
                or (self.move.attempt, self.move.epoch) != (b["attempt"], b["epoch"])
            ):
                self.cancel("stale_or_no_gain")
                return super().evaluate(facts, plan, benefit)
            if self.stage == "OFFER":
                if getattr(self.port, "async_readback", False) is True:
                    self.lookup_key = self._evidence_key(benefit)
                    self.receiving = self.queue.submit(self.port.readback)
                else:
                    self._receive(self.port.readback())
                return
        else:
            result = super().evaluate(facts, plan, benefit)
            if not ok or self.need or self.pending:
                return result
            self.source = source
            self.move = Request(
                self.job_id,
                **p.inbox.binding,
                request_id=secrets.token_hex(8),
                update=facts.common_update,
                minimum=0,
                target=1,
                retained=tuple(dict.fromkeys(facts.hosts)),
            )
        key = benefit["window"][-1], benefit["from_step"]
        if self.priced != key:
            work = Work.from_estimate(facts.common_update, benefit, dual=self.dual)
            self.port.move(self.move, self.source, work, self.budget_ms)
            self.record(
                "move" if self.priced is None else "refresh",
                request=asdict(self.move),
                source=self.source,
                work={k: v for k, v in asdict(work).items() if v is not None},
                net_s=benefit["conservative_saved_s"],
                **({"typical_net_s": benefit["saved_s"]} if self.dual else {}),
            )
            self.priced = key

    def handover(self, plan, restart=None):
        """The CM serializes plan changes. Competing launches must claim once."""
        req, approval = self.move, self.approval
        if self.hold or (self.planner.root / "hold.json").exists():
            raise ValueError("handover on hold")
        if (
            not self.grant
            or not req
            or not approval
            or any(plan.get(k) != v for k, v in approval.items())
            or req.job_id != self.job_id
            or approval["job"] != self.planner.manager.job_name
            or approval["request"] != req.request_id
            or self.grant["request"] != req.request_id
            or self.grant["status"] != "DELIVERED"
            or self.planner.inbox.binding != dict(attempt=req.attempt, epoch=req.epoch)
            or (approval["attempt"], approval["epoch"]) != (req.attempt, req.epoch)
            or approval["action"] != Action.REPLACE
            or approval["reason"] != "earlier_completion"
            or distinct(approval["original"]) != req.retained
            or self.source not in req.retained
            or not self._authorized_target(approval)
            or sorted([*distinct(approval["target"]), self.source])
            != sorted(self.grant["allocation"])
            or (
                not self.checkpoints
                and (not restart or tuple(approval["original"]) != req.retained)
            )
            or (
                self.checkpoints
                and tuple(approval["original"]) != self.checkpoints.layout.hosts
            )
        ):
            raise ValueError("unauthorized handover")
        # Exclusive creation blocks a second CM reading the same operation
        # directory. A partial marker means unknown outcome, never permission.
        claim(self.planner.root, req.request_id, approval)
        try:
            self.port.reconcile(req, self.grant["allocation"])
            self.activated = True
            return self._execute_handover(req, approval, restart)
        except Exception:
            self.escalate(
                "handover_interrupted", req, self.grant, approval["from_step"]
            )
            raise

    def _execute_handover(self, req, plan, restart):
        target = plan["target"]
        activation = dict(
            job=req.job_id,
            attempt=req.attempt,
            request=req.request_id,
            epoch=req.epoch + 1,
            hosts=target,
            checkpoint=plan["from_step"],
        )
        if self.elastic_return:
            activation["partition"] = plan["partition"]
        self.record("activate", plan=activation)
        if self.checkpoints:
            proof = self.checkpoints.run(activation, req, self.grant["allocation"])
            self.record("resumed", proof=proof)
        else:
            self.started("replace", req.request_id, activation["checkpoint"])
            proof = self._verify_replicas(req, activation, restart)
        self.finished(first=proof["first"])
        ack = dict(
            request=req.request_id,
            mode="replace",
            failed=target.index(self.grant["new_host"]),
            rank_to_host={str(i): h for i, h in enumerate(target)},
        )
        self.record("verified", reply=self.port.acknowledge(ack))
        self.record(
            "release",
            node=self.source,
            kept=self.port.release(req, self.source, list(distinct(target))),
        )
        return proof

    def _verify_replicas(self, req, activation, restart):
        target = activation["hosts"]
        proofs = list(restart(dict(activation, hosts=list(target))))
        if (
            sorted(x["rank"] for x in proofs) != list(range(len(target)))
            or len({x["state"] for x in proofs}) != 1
            or len({x["gradient"] for x in proofs}) != 1
            or any(
                not x["state"]
                or not x["gradient"]
                or x["step"] != activation["checkpoint"] + 1
                or x["host"] != target[x["rank"]]
                or any(
                    x[k] != activation[k]
                    for k in ("job", "request", "attempt", "epoch")
                )
                for x in proofs
            )
        ):
            self.escalate(
                "invalid_first_commit", req, self.grant, activation["checkpoint"]
            )
            raise ValueError("missing or inconsistent first step")
        self.record("resumed", proofs=proofs)
        return dict(
            request=req.request_id,
            epoch=activation["epoch"],
            first=proofs[0]["step"],
            hosts=target,
        )
