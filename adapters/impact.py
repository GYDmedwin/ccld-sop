"""Report verified operations independently of plans and capacity requests."""

import secrets

from ccld_sop.impact import OperationUpdate
from .outbox import JobOutbox


class JobReports(JobOutbox):
    name = "job-impact"
    record_type = OperationUpdate

    def send(self, row):
        self.port.report_impact(row)

    def transport(self, health, facts, review, follow_up):
        """Only a validated alternate-path delivery opens a transport operation."""
        self.poll()
        if health.get("transport") == "frames_repaired" and health.get("repairs"):
            # Coalesce connections within a step. A delayed batch may contain
            # more than one switch. Only the last one has comparable windows.
            switches = {}
            for item in health["repairs"]:
                switches.setdefault(item["step"], set()).add(item.get("primary"))
            latest = max(switches)
            for basis, rails in sorted(switches.items()):
                rail = next(iter(rails)) if len(rails) == 1 else None
                self._switch(
                    basis,
                    rail,
                    facts,
                    follow_up,
                    health if basis == latest else {},
                    review,
                )
        elif (
            health.get("transport") == "frame_repaired"
            and (health.get("repair") or {}).get("path") == "backup"
            and health.get("repair_step")
        ):
            self._switch(health["repair_step"], None, facts, follow_up, health, review)
        elif (
            self.last
            and self.last.action == "reroute"
            and self.last.result == "applied"
        ):
            # A missing stream after a real switch may need review. Missing
            # data alone can neither open a new operation nor certify progress.
            self._switch(self.last.basis, self.last.rail, facts, follow_up, None, None)

    def _switch(self, basis, rail, facts, follow_up, health, review):
        prev = self.last
        if prev and (prev.action != "reroute" or basis < prev.basis):
            return
        if prev and prev.basis != basis:
            prev = None
        if prev and prev.performance == "stable":
            return  # Later slowdowns alone cannot reopen a completed operation.
        current = facts.common_update
        resumed = (
            health is not None
            and not facts.interrupted
            and not facts.awaiting_progress
            and not facts.conflict
            and current is not None
            and current > basis
        )
        if prev and prev.result == "resumed" and not resumed:
            return  # A later alarm does not undo a verified operation.
        result = "resumed" if resumed else "applied"
        check = None
        if not resumed and (
            facts.interrupted
            or facts.conflict
            or (follow_up or {}).get("owner") == "operator"
        ):
            result = "unconfirmed"
            check = (follow_up or {}).get("reason") or "verify_progress"
        if prev and result == "applied":
            return

        performance = prev.performance if prev else "pending"
        loss = prev.loss_bp if prev else None
        if resumed and health:
            # Reuse the existing end-to-end windows. A slow DP group is not a
            # throughput measurement. Ignore incomplete and pre-switch windows.
            windows = health.get("windows", [])[-2:]
            if (
                health.get("performance") == "observed"
                and len(windows) == 2
                and windows[0]["first"] > basis
                and windows[-1]["last"] <= current
            ):
                state = health.get("training")
                losses = [w["step_loss"] for w in windows]
            elif (
                review
                and review.get("source") == "training_log"
                and review.get("first", 0) > basis
                and review.get("last") == current
                and review.get("losses")
            ):
                state, losses = review["state"], review["losses"]
            else:
                state, losses = None, None
            if state in ("stable", "degraded"):
                performance = state
                loss = int(10000 * min(losses)) if state == "degraded" else None

        if prev and (prev.result, prev.performance, prev.check) == (
            result,
            performance,
            check,
        ):
            return
        self._publish(
            operation=prev.operation if prev else secrets.token_hex(8),
            action="reroute",
            result=result,
            basis=basis,
            common=current,
            rail=rail,
            check=check,
            performance=performance,
            loss_bp=loss,
        )

    def execution(self, action, request, basis, *, first=None, check=None):
        """Called by the executor only. A proposed plan is never an operation."""
        if self.last and self.last.operation == request and self.last.check == check:
            return
        self._publish(
            operation=request,
            action=action,
            basis=basis,
            common=first,
            result="resumed" if first is not None else "unconfirmed",
            check=check,
        )
