"""Escalate an unresolved blocker without claiming a resource or an action."""

import secrets

from ccld_sop.impact import AssistanceUpdate
from ccld_sop.policy import Action
from .outbox import JobOutbox


class JobAssistance(JobOutbox):
    name = "job-assistance"
    record_type = AssistanceUpdate

    def send(self, row):
        self.port.report_assistance(row)

    def request(self, reason, common, request=None, progress="unconfirmed"):
        old = self.last
        active = old and old.state == "open"
        if active and (old.reason, old.request, old.progress) == (
            reason,
            request,
            progress,
        ):
            return
        self._publish(
            ticket=old.ticket if active else secrets.token_hex(8),
            state="open",
            reason=reason,
            common=common,
            request=request,
            progress=progress,
        )

    def handoff(self, hold, common, progress="unconfirmed"):
        # Keep the execution policy's old HOLD reason. A matching controller
        # receipt can tell the site exactly which deadline or lease ended.
        reason = hold["reason"]
        if hold.get("owner") == "user":
            self.request(reason, common, progress="interrupted")
            return
        if reason == "capacity_exhausted" and hold.get("site_reason"):
            reason = "capacity_" + hold["site_reason"]
        # A handoff acknowledgement can be missing after verified resumption.
        first = hold.get("first")
        if (
            isinstance(first, dict)
            and first.get("request") == hold["request"]
            and type(first.get("step")) is int
            and first["step"] > 0
        ):
            progress = "advanced"
            common = first["step"]
        self.request(reason, common, hold["request"], progress)

    def withdraw(self, common):
        self._publish(
            ticket=self.last.ticket,
            state="withdrawn",
            reason=self.last.reason,
            common=common,
            request=None,
        )

    def evaluate(self, plan, facts, follow_up, overdue, session):
        self.poll()
        progress = (
            "interrupted" if facts.interrupted and not facts.conflict else "unconfirmed"
        )
        if session.hold:
            self.handoff(session.hold, facts.common_update, progress)
            return
        # The ordinary scheduler queue and an in-flight delivery already have
        # an owner. A local observation gap can be transient during startup.
        waiting = (session.need and not session.delivery) or getattr(
            session, "receiving", None
        )
        if plan.action == Action.WAIT and not waiting:
            if follow_up and follow_up.get("owner") == "user":
                self.request(follow_up["reason"], facts.common_update, progress=progress)
                return
            if (
                follow_up
                and follow_up.get("owner") == "operator"
                and (
                    facts.interrupted
                    or facts.conflict
                    or overdue >= 0
                    or plan.reason
                    in ("reconcile_allocation", "missing_checkpoint_executor")
                )
            ):
                self.request(
                    follow_up["reason"], facts.common_update, progress=progress
                )
            return
        # Only the job's request ends here. An inspection, a change of ownership
        # or a HOLD cannot be resolved by an ordinary progress message.
        if self.last and self.last.state == "open" and not self.last.request:
            self.withdraw(facts.common_update)
