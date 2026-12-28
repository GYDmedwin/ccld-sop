"""CM lifecycle around the existing planner and FTCCL single-DP actuator."""

from dataclasses import asdict
import secrets
from ccld_sop.capacity import Request
from ccld_sop.policy import Action, Plan
from .checkpoints import distinct
from .sharing import Sharing


class Owner:
    """Serialize a one-generation local acquisition and voluntary handoff."""

    def __init__(
        self, port, pool, report, allow, record, *, allow_hard=False, previous=None
    ):
        from cluster_manager.runtime.recovery_policy import capacity_risk

        if report["attempt"] != port.scope[1] or report["size"] != len(pool.active):
            raise ValueError("stale registration")
        self.port, self.pool, self.record = port, pool, record
        self.allow = allow
        self.allow_hard = allow_hard
        self.frozen = False
        self.released_to = None
        # A fixed layout cannot shrink by redistributing DP microbatches.
        # The report uses the distinct active hosts for this executor.
        if report.get("engine") == "fixed_layout":
            if report.get("epoch") != port.scope[2] or not pool.active:
                raise ValueError("stale layout")
            minimum = 1
        else:
            minimum = capacity_risk(report)["minimum"]
        self.info = port.register(
            pool.active,
            minimum,
            allow,
            **({"previous": previous} if previous is not None else {}),
        )
        self.record("register", **self.info)

    def protection(self):
        cover = self.port.protection()
        self.record("protection", intended=self.released_to, **cover)
        return cover

    def poll(self, interrupted):
        if not self.allow or interrupted():
            return
        if self.frozen:
            if self.released_to and self.port.withdrawn(self.released_to):
                self.record(
                    "withdrawn",
                    version=self.port.version,
                    peer=self.released_to,
                    node=self.port.spare,
                )
                # The slot is no longer allocated locally. Never take it directly.
                self.released_to = None
            return
        peer = self.port.proposal()
        if not peer:
            return
        n = self.port.spare
        with self.pool.pool_lock:
            self.pool.normal_nodes()
            if interrupted() or n not in self.pool.backup_nodes():
                return
            self.frozen = True
            self.record(
                "consent",
                version=self.port.version,
                node=n,
                peer=peer,
                allow_hard=self.allow_hard,
            )
            result = (
                self.port.give(peer, allow_hard=True)
                if self.allow_hard
                else self.port.give(peer)
            )
            if result is None:
                self.frozen = False
                self.record("retained", peer=peer)
                return
            if sorted(self.pool.normal_nodes()) != sorted(self.pool.active):
                raise ValueError("native release not reflected in CM")
            self.released_to = peer
            self.record(
                "released", version=self.port.version, node=n, peer=peer, kept=result
            )

    def take(self, req, node):
        with self.pool.pool_lock:
            if self.frozen or not node or node != self.port.spare:
                raise ValueError("standby no longer available")
            self.frozen = True
            return self.port.use_local(req, node)


class StandbyCoordination(Sharing):
    """One session for a running job, its optional standby and a hard loss."""

    def __init__(
        self, planner, owner=None, *, port=None, profile=None, budget_ms, dual=False
    ):
        self.owner = owner
        port = owner.port if owner else port
        super().__init__(
            planner, port, port.scope[0], profile=profile, budget_ms=budget_ms, dual=dual
        )

    def evaluate(self, facts, plan, benefit):
        if (
            not self.owner
            or self.need
            or self.hold
            or self.move
            or plan.action != Action.REPLACE
            or plan.reason != "original_capacity_lost"
        ):
            return super().evaluate(facts, plan, benefit)
        p = self.planner
        dp = p.dp
        if plan.scope == "whole_job":
            if not self.checkpoints:
                return Plan(Action.WAIT, "missing_checkpoint_executor")
            self.checkpoints.layout.check_target(plan.target)
            kept = tuple(h for h in distinct(facts.hosts) if h in plan.target)
            added = set(plan.target) - set(kept)
            if (
                len(added) != 1
                or self.owner.port.spare not in added
                or p.resources.owned != set(plan.target)
            ):
                return Plan(Action.WAIT, "reconcile_allocation")
            node = self.owner.port.spare
            token, step = secrets.token_hex(8), facts.checkpoint
        elif (
            plan.scope == "pilot_dp_group"
            and facts.replay_from is not None
            and dp.phase == "WAITING_CAPACITY"
        ):
            r = dp.request
            node = plan.target[r["failed"]]
            token, step = r["request"], facts.replay_from
            kept = tuple(facts.hosts[i] for i in r["preserve"])
        else:
            return
        if node not in p.resources.spares or node not in p.resources.ready:
            raise ValueError("planner did not validate the spare")
        req = Request(
            self.job_id,
            **p.inbox.binding,
            request_id=token,
            update=step,
            minimum=0,
            target=1,
            retained=kept,
        )
        self.need = req
        self.delivery = self.owner.take(req, node)
        self.record("local", request=asdict(req), receipt=self.delivery)
