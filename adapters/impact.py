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
            switches, requests = {}, {}
            for item in health["repairs"]:
                switches.setdefault(item["step"], set()).add(item.get("primary"))
                if item.get("request"):
                    requests[item["step"]] = item["request"]
            latest = max(switches)
            for basis, rails in sorted(switches.items()):
                rail = next(iter(rails)) if len(rails) == 1 else None
                self._switch(
                    basis,
                    rail,
                    facts,
                    follow_up,
                    health if basis == latest else dict(reroute_request=requests.get(basis)),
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
            # The cluster protocol encodes a 16-hex operation ID.
            operation=(
                prev.operation
                if prev
                else ((health or {}).get("reroute_request") or secrets.token_hex(8))[
                    :16
                ]
            ),
            action="reroute",
            result=result,
            basis=basis,
            common=current,
            rail=rail,
            check=check,
            performance=performance,
            loss_bp=loss,
        )

    def stopped(self, request, step, samples, batch, *, previous=None):
        """Pin the last confirmed cursor after the old writers stop."""
        if (
            type(batch) is int
            and batch > 0
            and type(step) is int
            and step > 0
            and type(samples) is int
            and samples == step * batch
        ):
            prior = self.last or previous
            link = None
            if (
                prior
                and prior.job == self.job
                and prior.attempt == self.binding["attempt"]
                and prior.epoch in (self.binding["epoch"], self.binding["epoch"] - 1)
                and prior.result == "resumed"
                and prior.operation != request
                and (
                    prior.performance != "stable"
                    or prior.high_water is not None
                    and prior.common < prior.high_water
                )
            ):
                link = prior.operation
                # Another failure during replay must not lower the original goal.
                step = max(step, prior.high_water or 0)
            self.stop_cursor = (request, step, batch, link)

    def progress(self, inbox, review):
        """Revisit the original operation only on evidence from its verified successor."""
        self.poll()
        row = self.last
        if not row or row.high_water is None or row.result != "resumed":
            return
        if row.performance == "stable" and row.common > row.high_water:
            return  # Later unrelated slowdowns cannot reopen the old intervention.
        cursor = getattr(self, "stop_cursor", None)
        view = inbox.view
        steps = view.steps
        if (
            not cursor
            or cursor[0] != row.operation
            or inbox.job != row.job
            or view.attempt != row.attempt
            or view.epoch != row.epoch + 1
            or view.loaded != row.basis
            or view.exits
            or view.unavailable
            or not steps
            or steps.issue
            or steps.expected_load != row.basis
            or steps.first_after_load is None
            or steps.first_after_load > row.common
            or steps.updated != steps.common
            or steps.common is None
            or steps.common < row.common
            or steps.samples != steps.common * cursor[2]
        ):
            return
        common = steps.common
        state, loss = row.performance, row.loss_bp
        if (
            review
            and review.get("source") == "training_log"
            and review.get("first", 0) > steps.first_after_load
            and review.get("last") == common
            and len(review.get("losses", ())) == 2
            and review.get("state") in ("stable", "degraded")
        ):
            state = review["state"]
            loss = int(10000 * min(review["losses"])) if state == "degraded" else None
        crossed = (
            row.common < row.high_water <= common
            or row.common == row.high_water < common
        )
        if state == row.performance and not crossed:
            return
        self._publish(
            operation=row.operation,
            action=row.action,
            result=row.result,
            basis=row.basis,
            high_water=row.high_water,
            previous=row.previous,
            common=common,
            performance=state,
            loss_bp=loss,
        )

    def execution(self, action, request, basis, *, first=None, check=None):
        """Called by the executor only. A proposed plan is never an operation."""
        if self.last and self.last.operation == request and self.last.check == check:
            return
        cursor = getattr(self, "stop_cursor", None)
        track = (
            first is not None and cursor and cursor[0] == request and cursor[1] >= basis
        )
        self._publish(
            operation=request,
            high_water=cursor[1] if track else None,
            previous=cursor[3] if track else None,
            action=action,
            basis=basis,
            common=first,
            result="resumed" if first is not None else "unconfirmed",
            check=check,
        )
