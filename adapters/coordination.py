"""Optional capacity client for a CM Planner. The trainer never waits on an ASK."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import secrets
import subprocess
import time

from ccld_sop.capacity import CapacityPort, Request, demand
from ccld_sop.elastic import ElasticPlan
from ccld_sop.policy import Action, Plan
from .checkpoints import CheckpointRestart, LocalRetryStopped, claim, distinct
from ccld_sop.impact import USER_BLOCKERS


class Coordination:
    def __init__(self, planner, port: CapacityPort, job_id, *, budget_ms, profile=None):
        if getattr(planner, "executor", None) is not None:
            raise ValueError("manager already has an execution owner")
        self.planner = planner
        self.port = port
        self.job_id = str(job_id)
        self.budget_ms = budget_ms
        self.profile = profile or {}
        # Only a read-only lookup may overlap the original, possibly blocked reply.
        workers = 2 if getattr(port, "supports_delivery_lookup", False) is True else 1
        self.queue = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="capacity")
        self.pending = self.last_window = self.need = self.delivery = None
        self.hold = None
        self.checkpoints = None
        self.activated = False
        self.proof = None
        self.resumption = None
        self.read_dp = self.restart = None
        self.origin = None
        self.origin_exits = None
        self.needs_replay = False
        self.log = planner.root / "capacity.jsonl"
        self.sequence = 0
        ticket = planner.root / "hold.json"
        if ticket.exists():
            saved = json.loads(ticket.read_text())
            if (
                saved.get("job") != self.job_id
                or saved.get("action") != "HOLD"
                or any(saved.get(k) != v for k, v in planner.inbox.binding.items())
            ):
                raise ValueError("hold belongs to another execution")
            self.hold = saved
        self.operation = None
        self.reports = getattr(planner, "reports", None)
        self.assistance = getattr(planner, "assistance", None)
        self.bound_reports = False
        self.bound_assistance = False
        if self.reports and getattr(port, "supports_impacts", False) is True:
            if port.scope[0] != self.job_id:
                raise ValueError("foreign report destination")
            self.reports.connect(port)
            self.bound_reports = True
        if self.assistance and getattr(port, "supports_assistance", False) is True:
            if port.scope[0] != self.job_id:
                raise ValueError("foreign assistance destination")
            self.assistance.connect(port)
            self.bound_assistance = True
        planner.capacity = self

    def started(self, action, request, basis):
        # Set only when control actually reaches an actuator. No notice on
        # publication, evaluation, reconciliation or an unused authorization.
        self.operation = (action, request, basis)

    def finished(self, *, first=None, check=None):
        if self.operation and first is not None:
            self.resumption = dict(request=self.operation[1], step=first)
        if self.reports and self.operation:
            self.reports.execution(*self.operation, first=first, check=check)
        self.operation = None

    def bind_checkpoint(self, retire, launch, *, elastic=None):
        """Explicit opt-in. Bind while all original workers are still registered."""
        if (
            self.need
            or self.hold
            or getattr(self, "move", None)
            or self.activated
            or getattr(self.planner, "executor", None) is self
        ):
            raise ValueError("cannot change executor during handoff")
        self.checkpoints = CheckpointRestart(self.planner, retire, launch, elastic=elastic)

    def enable_execution(self, *, read_dp=None, restart=None):
        """Opt into execution by the manager's existing publish loop.

        A site supplies mechanisms, never the decision or a target host.
        restart is the compact replicated-worker launcher for optional moves.
        """
        p = self.planner
        if (
            p.capacity is not self
            or p.executor
            or self.activated
            or self.hold
            or (p.root / "hold.json").exists()
        ):
            raise ValueError("execution owner unavailable")
        callbacks = [f for f in (read_dp, restart) if f is not None]
        if (
            not (self.checkpoints or callbacks)
            or not all(map(callable, callbacks))
            or (restart is not None and self.checkpoints)
        ):
            raise ValueError("invalid runtime binding")
        self.read_dp, self.restart = read_dp, restart
        p.executor = self

    def dispatch(self):
        """Consume the current publication once. WAIT and CONTINUE are observations."""
        p = self.planner
        if getattr(p, "job_link", None) and not p.job_link.active:
            return
        plan = p.previous
        if not plan or plan["action"] in (Action.CONTINUE, Action.WAIT):
            return
        if (
            self.hold
            or self.activated
            or p.capacity is not self
            or p.executor is not self
            or p.dirty
            or p.pending
            or plan["mode"] != "managed"
            or plan["job"] != p.manager.job_name
            or any(plan.get(k) != v for k, v in p.inbox.binding.items())
            or json.loads(p.path.read_text()) != plan
            or (p.root / "hold.json").exists()
        ):
            raise ValueError("stale or already consumed plan")
        if plan["scope"] == "pilot_dp_group":
            if (
                not self.read_dp
                or not self.need
                or plan.get("request") != self.need.request_id
            ):
                raise ValueError("unbound DP execution")
            activation = self.activate_dp(plan)
            if not activation:
                raise ValueError("unconfirmed DP placement")
            self.proof = self.run_dp(activation, self.read_dp)
        elif getattr(self, "approval", None):
            self.proof = self.handover(plan, self.restart)
        else:
            self.proof = self.execute_checkpoint(plan)

    def close(self):
        if getattr(self.planner, "executor", None) is self:
            self.planner.executor = None
        self.queue.shutdown(wait=True, cancel_futures=True)
        if self.bound_reports:
            self.reports.close()
            self.bound_reports = False
        if self.bound_assistance:
            self.assistance.close()
            self.bound_assistance = False

    def record(self, event, **kw):
        self.sequence += 1
        with self.log.open("a") as f:
            print(
                json.dumps(
                    dict(
                        event=event,
                        mono=time.monotonic_ns(),
                        order=self.sequence,
                        common=self.planner.updated,
                        **kw
                    )
                ),
                file=f,
            )

    def _exchange(self, request):
        start = time.monotonic_ns()
        reply = self.port.quote(request)
        return reply, start, time.monotonic_ns()

    def price_delay(self, quote):
        return quote.ready_in_s

    def ask(self, facts, report):
        """One request per newly measured window. A late quote prices current work."""
        if self.need:
            return None
        binding = self.planner.inbox.binding
        hosts = tuple(dict.fromkeys(facts.hosts))
        window = report["window"][-1]
        quote = None
        if self.pending:
            request, future = self.pending
            if not future.done():
                return None
            self.pending = None
            try:
                reply, start, end = future.result()
                if (
                    reply.request != request
                    or request.retained != hosts
                    or binding["attempt"] != request.attempt
                    or binding["epoch"] != request.epoch
                    or facts.common_update < request.update
                    or window != self.last_window
                ):
                    raise ValueError("stale quote")
                self.record("quote", call_start=start, call_end=end, **asdict(reply))
                quote = reply
            except Exception as error:
                self.record("quote_failed", error=type(error).__name__)
        if window != self.last_window:
            # Drain an old reply first. This test only suppresses a *new* ASK.
            # Do not consume the window, as a new estimate can change the answer.
            if "stay_s" in report and self.profile:
                from .performance import handover, initialization

                inbox = self.planner.inbox
                init = None
                if not getattr(self, "elastic_return", None) and "pause_s" not in self.profile:
                    obs = getattr(inbox, "_transport_health", None)
                    init = initialization(getattr(inbox, "start", None),
                                          getattr(obs, "layouts", {}).get(0))
                timing = handover({**self.profile, **binding}, init)
                if timing and report["stay_s"] <= timing.typical:
                    report.update(pause_s=timing.typical, handover=asdict(timing))
                    return None
            request = Request(
                self.job_id,
                **binding,
                request_id=secrets.token_hex(8),
                update=facts.common_update,
                minimum=0,
                target=1,
                retained=hosts
            )
            self.record("ask", request=asdict(request), rates=report["rates"])
            self.pending = request, self.queue.submit(self._exchange, request)
            self.last_window = window
        delay = self.price_delay(quote) if quote else None
        if delay is None:
            return None
        # No candidate is exposed to the activation path, even at ETA=0.
        return dict(
            self.profile,
            **binding,
            job=self.planner.manager.job_name,
            update=facts.common_update,
            ready_in_s=delay,
            candidate=None,
            quote_id=quote.request.request_id
        )

    def poll(self):
        if self.need and not self.delivery and not self.hold:
            b = self.planner.inbox.binding
            if (b["attempt"], b["epoch"]) != (self.need.attempt, self.need.epoch):
                raise ValueError("delivery from stale execution")
            receipt = self.port.readback()
            if receipt is None:
                return
            if receipt.get("request") != self.need.request_id:
                raise ValueError("foreign delivery")
            if receipt["status"] == "DELIVERED":
                host = receipt["new_host"]
                if (
                    not host
                    or host in self.need.retained
                    or sorted(receipt["allocation"])
                    != sorted((*self.need.retained, host))
                ):
                    raise ValueError("unexpected allocation")
            elif receipt["status"] != "NO_CAPACITY":
                raise ValueError("unconfirmed grant")
            self.delivery = receipt
            self.planner.refresh = True
            self.record("readback", receipt=receipt)
            if receipt["status"] == "NO_CAPACITY" and self.need.minimum:
                dp = getattr(self.planner, "dp", None)
                if dp and dp.phase == "WAITING_CAPACITY":
                    if dp.observe(dict(receipt, kind="delivery", **b)) != "HOLD_DP":
                        raise ValueError("unmatched hard request")
                self.escalate(
                    "capacity_exhausted", self.need, receipt, self.need.update
                )

    def escalate(self, reason, request, receipt, committed):
        """A supervisor ticket, never an ACK, a new NEED or a forced release."""
        if self.hold:
            return
        allocation = receipt.get("allocation", list(request.retained))
        try:
            native = self.port.reconcile(request, allocation)
            if not isinstance(native, dict):
                raise ValueError("missing native proof")
        except Exception as exc:
            native = dict(unknown=type(exc).__name__)
            if reason in USER_BLOCKERS:
                reason = "restart_unconfirmed"
        first = getattr(getattr(self.planner, "dp", None), "first_commit", None)
        # A missing ACK or return receipt after observed training progress
        # leaves a site obligation. It cannot revoke the job's observation.
        if self.resumption and self.resumption["request"] == request.request_id:
            first = first or self.resumption
            reason = "unconfirmed_completion"
        self.hold = dict(
            job=request.job_id,
            attempt=request.attempt,
            epoch=request.epoch,
            request=request.request_id,
            committed=committed,
            first=first,
            reason=reason,
            status=receipt["status"],
            native=native,
            allocation=allocation,
            action="HOLD",
            owner="operator",
            next_check="verify current allocation and workers before any retry or release",
            monotonic_ns=time.monotonic_ns(),
        )
        if reason in USER_BLOCKERS and receipt["status"] == "LOCAL" and not self.need:
            # A witnessed exit of the entire new group is a known failed retry.
            # No grant is outstanding and no resumption can be reported.
            self.operation = None
            self.hold.update(owner="user", next_check="review the job before retrying")
        if receipt.get("site_reason"):
            self.hold["site_reason"] = receipt["site_reason"]
        if (
            reason in ("invalidated_request", "capacity_exhausted")
            and request == self.need
            and request.minimum
            and not (self.operation or self.activated or first)
        ):
            self.hold["retained"] = sorted(request.retained)
            self.hold["survivors"] = self.needs_replay
        self.record("escalated", **self.hold)
        from cluster_manager.runtime.sop import atomic_json

        atomic_json(self.planner.root / "hold.json", self.hold)
        # A failed actuator can retire the planner before another evaluation.
        # Persist the handoff separately even if nothing was executed.
        if self.assistance:
            self.assistance.handoff(
                self.hold, self.planner.updated,
                "interrupted" if getattr(self, "interrupted", False) else "unconfirmed",
            )
        self.finished(check=reason)

    def recheck(self):
        """Consume one site fact before normal planning. Never replay a plan."""
        h, p = self.hold, self.planner
        if (
            not h
            or not h.get("retained")
            or not self.bound_assistance
            or self.activated
            or self.operation
            or self.resumption
            or h.get("first")
            or h["reason"] not in ("invalidated_request", "capacity_exhausted")
            or self.assistance.disabled
            or self.assistance.volatile
        ):
            return
        req, last = h["request"], self.assistance.last
        if (
            not last
            or last.state != "open"
            or last.request != req
            or last.progress == "advanced"
            or (self.need and self.need.request_id != req)
            or (self.job_id, h["attempt"], h["epoch"]) != self.port.scope
            or p.inbox.binding != dict(attempt=h["attempt"], epoch=h["epoch"])
        ):
            return
        dp = p.dp if h["survivors"] else None
        if h["survivors"] and (
            not dp
            or dp.phase not in ("HOLD", "WAITING_CAPACITY")
            or not dp.request
            or dp.request["request"] != req
            or dp.plan
        ):
            return
        path = p.root / "hold.json"
        marker = p.root / f"handover-{req}.json"
        expected = dict(
            job=self.job_id,
            **p.inbox.binding,
            request=req,
            ticket=last.ticket,
            revision=last.revision,
            status="NO_CAPACITY",
            allocation=h["retained"],
        )
        try:
            if json.loads((p.root / "recheck.json").read_text()) != expected:
                return
            if json.loads(path.read_text()) != h:
                return
            if h["reason"] == "invalidated_request":
                if json.loads(marker.read_text()) != dict(
                    action="withdraw", request=req
                ):
                    return
            elif marker.exists():
                return
            if self.port.confirm_unused(req, h["retained"]) is not True:
                return
            path.replace(p.root / f"reviewed-{req}.json")
        except (
            ValueError,
            KeyError,
            TypeError,
            OSError,
            RuntimeError,
            subprocess.SubprocessError,
        ):
            return
        self.need = self.delivery = self.hold = None
        self.origin = self.origin_exits = None
        self.needs_replay = False
        if dp:
            # _survivor_point still validates current workers and committed step.
            dp.request = dict(dp.request, request=secrets.token_hex(8))
            dp.phase = "WAITING_CAPACITY"
        p.refresh = p.dirty = True
        self.assistance.withdraw(p.updated)
        self.record("rechecked", **expected)

    def reconsider(self, facts):
        """Revalidate a minimum request before the native readback can claim it."""
        req = self.need
        if not req or not req.minimum or self.hold or self.activated:
            return
        p = self.planner
        surviving = tuple(
            h for h in distinct(facts.hosts) if h not in p.resources.unavailable
        )
        point = facts.replay_from if self.needs_replay else facts.checkpoint
        if (
            not facts.conflict
            and req.update == point
            and self.origin == facts.hosts
            and self.origin_exits == set(getattr(getattr(p, "view", None), "exits", ()))
            and p.inbox.binding == dict(attempt=req.attempt, epoch=req.epoch)
            and req.retained == surviving
        ):
            return
        # Never release after activation, or when native ownership cannot be
        # reconstructed. A successful abort still requires a new CM decision.
        proof = self.delivery or dict(status="UNCONFIRMED")
        try:
            claim(
                p.root,
                req.request_id,
                {"action": "withdraw", "request": req.request_id},
            )
            self.port.withdraw_need(req, self.delivery)
            proof = dict(status="WITHDRAWN", allocation=list(req.retained))
            self.record("withdrawn", request=req.request_id)
        except Exception as exc:
            self.record(
                "withdrawal_unknown", request=req.request_id, error=type(exc).__name__
            )
        self.escalate("invalidated_request", req, proof, req.update)

    def evaluate(self, facts, plan, benefit):
        if benefit and benefit.get("quote_id"):
            self.record("estimate", **benefit)
        if self.hold:
            return Plan(Action.WAIT, self.hold["reason"])
        if self.need:
            self.reconsider(facts)
            if self.hold:
                return Plan(Action.WAIT, self.hold["reason"])
            if (
                self.delivery
                and self.delivery.get("survivors_only")
                and (
                    plan.reason == "no_authorized_spare"
                    and facts.replay_from == self.need.update
                )
            ):
                return self._shrink_plan()
            return
        p = self.planner
        # Resolve partial device loss within the existing grant before a host
        # restart or a minimum request. A live survivor replay has its own proof.
        if (
            self.checkpoints
            and self.checkpoints.elastic is not None
            and facts.replay_from is None
            and facts.checkpoint is not None
            and (
                plan.action in (Action.RESTART, Action.REPLACE)
                or plan.reason == "no_authorized_spare"
            )
        ):
            if getattr(self, "move", None) or (self.pending and not self.pending[1].done()):
                return Plan(Action.WAIT, "pending_delivery")
            self.pending = None  # a completed advisory quote has no resource rights
            try:
                choice = self.checkpoints.partition(facts.checkpoint)
            except (OSError, ValueError, RuntimeError, TypeError, KeyError):
                return Plan(Action.WAIT, "unverified_partition")
            if choice is not None:
                hosts, command, _ = choice
                return ElasticPlan(
                    Action.SHRINK, "elastic_checkpoint", hosts, "elastic_checkpoint",
                    facts.checkpoint, partition=command,
                )
        # Owned standby use has a receipt from the owner path. A surplus
        # inventory entry alone cannot bind the executor to a replacement.
        if plan.action == Action.REPLACE and getattr(p, "executor", None) is self:
            return Plan(Action.WAIT, "reconcile_allocation")
        dp = p.dp if facts.replay_from is not None else None
        minimum, target = demand(plan, dp is not None and dp.request["minimum"] == 0)
        if not target:
            return
        if (
            not dp
            and self.checkpoints is None
            and getattr(self.port, "requires_executor", False) is True
        ):
            return Plan(Action.WAIT, "missing_checkpoint_executor")
        if self.pending:
            # Do not allow an in-flight quote to overwrite a grant in the single mailbox.
            if not self.pending[1].done():
                return
            self.pending = None
        hosts = tuple(
            h for h in dict.fromkeys(facts.hosts) if h not in p.resources.unavailable
        )
        if p.resources.owned is not None and set(hosts) != p.resources.owned:
            # A failed job-local check cannot shrink Slurm membership. The
            # scheduler must account for held nodes before accepting a claim.
            return Plan(Action.WAIT, "reconcile_allocation")
        if target != 1 or not hosts:
            return Plan(Action.WAIT, "reconcile_allocation")
        if not dp and facts.checkpoint is None:
            return Plan(Action.WAIT, "no_recovery_point")
        req = Request(
            self.job_id,
            **p.inbox.binding,
            request_id=dp.request["request"] if dp else secrets.token_hex(8),
            update=facts.replay_from if dp else facts.checkpoint,
            minimum=minimum,
            target=target,
            retained=hosts
        )
        self.need = req
        self.origin = facts.hosts
        self.origin_exits = set(getattr(getattr(p, "view", None), "exits", ()))
        self.needs_replay = dp is not None
        if not minimum:
            # No public capacity is required. The DP policy already accepts
            # NO_CAPACITY for a validated, equal-microbatch survivor layout.
            self.delivery = dict(
                kind="delivery",
                status="NO_CAPACITY",
                request=req.request_id,
                new_host=None,
                allocation=list(hosts),
                survivors_only=True,
            )
            self.record("survivors", request=asdict(req))
            return self._shrink_plan()
        self.record("submit", request=asdict(req), budget_ms=self.budget_ms)
        self.port.submit(req, self.budget_ms)

    def execute_checkpoint(self, plan):
        """Execute a fixed restart, replacement or job-local checkpoint reshard."""
        p, engine, req = self.planner, self.checkpoints, self.need
        if (
            self.hold
            or not engine
            or self.activated
            or not plan
            or plan != p.previous
            or p.pending
            or json.loads(p.path.read_text()) != plan
            or plan["job"] != p.manager.job_name
            or plan["scope"] not in ("whole_job", "elastic_checkpoint")
            or any(plan.get(k) != v for k, v in p.inbox.binding.items())
            or tuple(plan["original"]) != engine.layout.hosts
            or getattr(self, "move", None)
        ):
            raise ValueError("unauthorized checkpoint restart")
        old, target = engine.layout.hosts, tuple(plan["target"])
        elastic = plan["scope"] == "elastic_checkpoint"
        if not elastic:
            engine.layout.check_target(target)
        elif (
            req or not engine.elastic
            or plan["action"] != Action.SHRINK or not plan.get("partition")
        ):
            raise ValueError("unauthorized elastic restart")
        step = plan["from_step"]
        if req:
            if (
                self.needs_replay
                or (
                    not req.minimum
                    and not (
                        self.delivery
                        and self.delivery.get("local")
                        and getattr(self, "owner", None)
                    )
                )
                or not self.delivery
                or self.delivery["status"] != "DELIVERED"
                or req.update != step
                or self.delivery["request"] != req.request_id
                or req.attempt != plan["attempt"]
                or req.epoch != plan["epoch"]
                or plan["action"] != Action.REPLACE
                or plan.get("request") != req.request_id
                or set(old) - set(req.retained)
                != set(p.resources.unavailable) & set(old)
                or len(set(old) - set(req.retained)) != 1
                or target
                != tuple(
                    h if h in req.retained else self.delivery["new_host"] for h in old
                )
            ):
                raise ValueError("unmatched minimum grant")
            receipt = self.delivery
        else:
            if not elastic and (plan["action"] != Action.RESTART or old != target):
                raise ValueError("unauthorized local restart")
            req = Request(
                self.job_id,
                **p.inbox.binding,
                request_id=secrets.token_hex(8),
                update=step,
                minimum=0,
                target=1,
                retained=distinct(target)
            )
            receipt = dict(
                status="LOCAL", allocation=list(p.resources.owned or req.retained)
            )
        claim(p.root, req.request_id if self.need else "local", plan)
        try:
            self.port.reconcile(req, receipt["allocation"])
            if (
                not set(target) <= set(receipt["allocation"])
                or not set(target) <= p.resources.ready
            ):
                raise ValueError("ineligible target hosts")
            self.activated = True
            activation = dict(
                job=self.job_id,
                attempt=req.attempt,
                epoch=req.epoch + 1,
                request=req.request_id,
                checkpoint=step,
                hosts=list(target),
            )
            if elastic:
                activation["partition"] = plan["partition"]
            self.record("activate", plan=activation)
            proof = engine.run(activation, req, receipt["allocation"])
            self.record("resumed", proof=proof)
            self.finished(first=proof["first"])
            reply = "LOCAL"
            if self.need:
                failed = next(i for i, h in enumerate(old) if h not in req.retained)
                reply = self.port.acknowledge(
                    dict(
                        request=req.request_id,
                        mode="replace",
                        failed=failed,
                        rank_to_host={str(i): h for i, h in enumerate(target)},
                    )
                )
            self.record("verified", reply=reply, first=proof)
            return proof
        except LocalRetryStopped as failure:
            self.escalate(str(failure), req, receipt, step)
            return None
        except Exception:
            self.escalate("restart_unconfirmed", req, receipt, step)
            raise

    def _shrink_plan(self):
        return Plan(
            Action.SHRINK,
            "survivors_fit",
            self.need.retained,
            "pilot_dp_group",
            self.need.update,
        )

    def activate_dp(self, plan):
        p = self.planner
        if (
            self.hold
            or not self.delivery
            or not plan
            or plan["action"] not in (Action.REPLACE, Action.SHRINK)
            or plan["scope"] != "pilot_dp_group"
            or plan["from_step"] != self.need.update
            or p.dp.phase != "WAITING_CAPACITY"
        ):
            return None
        binding = p.inbox.binding
        if (binding["attempt"], binding["epoch"]) != (
            self.need.attempt,
            self.need.epoch,
        ):
            raise ValueError("stale activation")
        if plan["action"] == Action.SHRINK:
            if (
                self.need.minimum
                or not self.delivery.get("survivors_only")
                or tuple(plan["target"]) != self.need.retained
                or not set(self.need.retained) <= p.resources.ready
            ):
                raise ValueError("unsafe shrink")
            self.port.reconcile(self.need, self.need.retained)
        elif self.delivery["status"] != "DELIVERED":
            return None
        claim(p.root, self.need.request_id, plan)
        try:
            if p.dp.observe(dict(self.delivery, **p.inbox.binding)) != "ACTIVATE_DP":
                raise ValueError("DP declined grant")
            activation = p.dp.plan
            if [
                activation["rank_to_host"][str(r)] for r in activation["members"]
            ] != list(plan["target"]):
                raise ValueError("CM and DP disagree on placement")
            self.record("activate", plan=activation)
            self.activated = True
            return activation
        except Exception:
            self.escalate(
                "invalid_dp_activation", self.need, self.delivery, self.need.update
            )
            raise

    def run_dp(self, activation, read):
        """Use the existing FTCCL file actuator and validate both old and new epochs."""
        from cluster_manager.runtime.sop import atomic_json

        dp = self.planner.dp
        if (
            self.hold
            or (self.planner.root / "hold.json").exists()
            or not self.activated
            or not activation
            or activation != dp.plan
            or dp.phase != "ACTIVATING"
            or activation["request"] != self.need.request_id
            or self.planner.inbox.binding
            != dict(attempt=self.need.attempt, epoch=self.need.epoch)
        ):
            raise ValueError("no authorized activation")
        try:
            if activation["mode"] == "replace":
                self.port.reconcile(self.need, self.delivery["allocation"])
            atomic_json(self.planner.root / "plan.json", activation)
            self.started(activation["mode"], activation["request"], self.need.update)
        except Exception:
            self.escalate(
                "dp_dispatch_unconfirmed", self.need, self.delivery, self.need.update
            )
            raise
        try:
            dp.observe(read("first_commit.json"))
            if not dp.first_commit:
                raise ValueError("missing first commit")
            self.record("resumed", proof=dp.first_commit)
            dp.observe(read("committed.json"))
            if dp.phase != "VERIFIED":
                raise ValueError("missing verified training progress")
            self.finished(first=dp.first_commit["step"])
            if activation["mode"] == "shrink":
                self.port.reconcile(self.need, self.need.retained)
                reply = "LOCAL"
            else:
                reply = self.port.acknowledge(dp.plan)
            self.record("verified", reply=reply, first=dp.first_commit)
            return dp.first_commit
        except Exception as exc:
            reason = (
                "unconfirmed_completion"
                if dp.first_commit
                else "unconfirmed_first_commit"
            )
            self.escalate(reason, self.need, self.delivery, self.need.update)
            if not isinstance(exc, TimeoutError):
                raise
