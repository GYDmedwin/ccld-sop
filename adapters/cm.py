"""Opt-in planning adapter. The registered CM loop is the only writer of plans."""

from dataclasses import asdict, replace
import json
import secrets
import time

from cluster_manager.event.event_bus import EventType
from cluster_manager.runtime.job_state_machine import JobCommand
from cluster_manager.runtime.sop import atomic_json
from cluster_manager.runtime.recovery_policy import RecoveryPolicy
from cluster_manager.config.global_config import (
    TRAIN_NO_UPDATE_THRESHOLD,
    INTERVAL_MONITOR,
    logger,
)
from ccld_sop.policy import Action, Evidence, Plan, Resources, decide
from ccld_sop.impact import USER_BLOCKERS
from adapters.observation import TrainingReview
from adapters.runtime import RuntimeInbox, DEVICE_KINDS
from adapters.impact import JobReports
from adapters.assistance import JobAssistance
from adapters.resources import recheck
from adapters.performance import consider


class DecisionInbox(RuntimeInbox):
    def __init__(self, root, job_name):
        super().__init__(root, job_name)
        self.skipped = False
        self.opened_wait = False
        self.start = None
        meta = json.loads((self.root / "manifest.json").read_text())
        self.retry_through = None
        if "restart" in meta:
            record = meta["restart"]
            high = record["high_water"]
            if (
                record["job"] != self.job
                or any(record[k] != v for k, v in self.binding.items())
                or record["basis"] != meta.get("resume_step")
                or type(record["basis"]) is not int
                or type(high) is not int or high < record["basis"]
            ):
                raise ValueError("invalid restart history for this generation")
            self.retry_through = high
        expected = meta.get("transport_ranks", [])
        if (
            not isinstance(expected, list)
            or any(type(i) is not int or not 0 <= i < self.view.world for i in expected)
            or len(expected) != len(set(expected))
        ):
            raise ValueError("invalid transport observation scope")
        self.expected = tuple(expected)
        self.review = TrainingReview(
            self._transport_health, meta.get("reference_step_ms")
        )

    def pending_evidence(self):
        """A bounded poll may have stopped partway through a recovery stream."""
        for path, offset in self.offsets.items():
            if path.parent.name not in ("watch", "events", "steps"):
                continue
            try:
                if path.stat().st_size > offset:
                    with path.open("rb") as stream:
                        stream.seek(offset)
                        if stream.readline().endswith(b"\n"):
                            return True
            except OSError:
                return True
        return False

    def receive(self, event):
        m = event.payload
        pending = len(self.view.alerts) + len(self.view.pair_waits)
        summary = super().receive(event)
        # One input can open at most one wait. Receipts, duplicate alarms
        # and late completions must not move that wait's progress boundary.
        self.opened_wait = len(self.view.alerts) + len(self.view.pair_waits) > pending
        if (
            m.get("kind") == "process_start"
            and m.get("rank") == 0
            and self.start is None
        ):
            active = self.view.instances.get(0)
            if active and (m.get("instance"), m.get("pid")) == (
                active["instance"],
                active["pid"],
            ):
                self.start = m
        return summary

    def accepts(self, event):
        payload = event.payload
        if str(payload.get("job", self.job)) != str(self.job):
            return False
        return all(payload.get(k, v) == v for k, v in self.binding.items())


class Planner:
    def __init__(self, manager):
        self.manager = manager
        self.inbox = manager.ctx.sop_inbox
        job_id = getattr(manager.slurm_mgr, "current_job_id", None)
        self.reports = JobReports(self.inbox, job_id)
        self.assistance = JobAssistance(self.inbox, job_id)
        self.runtime_updates = ()
        self.view = self.inbox.view
        self.root = self.inbox.root
        self.path = self.root / "cm-plan.json"
        self.pending = None
        self.down = set()
        self.refresh = True
        self.probe_key = None
        self.capacity = None
        self.executor = None
        self.last_benefit = None
        self.retry_after = 0
        self.resources = Resources()
        self.reviews = {}
        self.next_review = 0
        self.updated = None
        self.last_coverage = None
        self.last_follow_up = None
        from adapters.inspection import JobCheck
        self.site_check = JobCheck(self.root)
        self.progress_at = time.monotonic()
        self.alarm_at = None
        self.transport = False
        self.blocked = False
        self.block_reason = None
        self.previous = None
        self.dp = None
        self.dirty = True
        state = self.root / "state.json"
        if state.exists():
            info = json.loads(state.read_text())
            if info.get("engine") == "ftccl_single_dp":
                if (
                    any(info[k] != v for k, v in self.inbox.binding.items())
                    or str(info["job"]) != manager.job_name
                ):
                    raise ValueError("foreign survivor state")
                self.dp = RecoveryPolicy(info, self.root)
        if self.path.exists():
            prior = json.loads(self.path.read_text())
            if prior.get("job") != manager.job_name or any(
                prior.get(k) != v for k, v in self.inbox.binding.items()
            ):
                raise ValueError("new generations require a fresh evidence directory")
            self.previous = prior

    def handle(self, event):
        """After Inbox.receive. A log message alone cannot blacklist a host."""
        m = event.payload
        self.dirty = True
        if event.type == EventType.RECOVERY_EVIDENCE:
            if self.inbox.requirement_conflict and not self.blocked:
                self.blocked = True
                self.block_reason = "unchanged_input_conflict"
            if m.get("kind") == "step_end" and m.get("skipped"):
                self.inbox.skipped = True
            if self.inbox.opened_wait:
                self.alarm_at = (self.view.steps.updated if self.view.steps else 0) or 0
            if (
                self.dp
                and m.get("kind") in ("H1", "resolved", "process_exit")
                and not m.get("planned")
            ):
                try:
                    self.dp.observe(m)
                except (KeyError, ValueError, TypeError, IndexError):
                    self.blocked = True
                    self.block_reason = "invalid_survivor_evidence"
            return True
        if event.type == EventType.NHC_MONITOR:
            if m.get("type") == "job_release":
                self.blocked = True
                self.block_reason = "allocation_released"
            else:
                self.down.difference_update(m.get("rechecked_healthy") or [])
                self.down.update(m.get("abnormal_nodes") or [])
                self.refresh = True
            return True
        if event.type == EventType.LOG_MONITOR:
            kind = m.get("type")
            if kind == "iter":
                self.inbox.review.observe(m)
            if kind in ("hang", "exit", "timeout"):
                step = self.view.steps.updated if self.view.steps else None
                hint = m.get("cur_iter")
                if not (type(hint) is int and step and hint < step):
                    self.alarm_at = step or 0
                return True
            if kind in ("loss", "inf"):
                self.blocked = True
                self.block_reason = "training_" + kind
                return True
        return False

    def _survivor_point(self, hosts):
        dp = self.dp
        if self.executor and not self.executor.read_dp:
            return None
        if not dp or dp.phase != "WAITING_CAPACITY" or not dp.request:
            return None
        b = dp.binding
        if (
            tuple(b["hosts"]) != hosts
            or b["members"] != list(range(len(hosts)))
            or set(self.view.groups) != {("DP", tuple(b["members"]))}
            or (self.updated is not None and self.updated != b["committed"])
            or len(set(hosts)) != len(hosts)
            or set(self.view.exits) != {dp.request["failed"]}
            or hosts[dp.request["failed"]] not in self.resources.unavailable
            or any(
                self.view.instances[r]["pid"] != b["pids"][str(r)] for r in b["members"]
            )
        ):
            return None
        return b["committed"]

    def _review(self, host, owned, finding=None):
        # A device symptom is a reason for a site check. Only a failed
        # whole-host test excludes the current job's surviving devices.
        entry = self.reviews.get(host)
        if not entry or entry["status"] == "NORMAL":
            entry = self.reviews[host] = dict(
                ticket=secrets.token_hex(8), status="local_check_failed"
            )
            if finding:
                entry.update(finding=finding, component=True)
        elif not finding:
            entry.pop("component", None)
        if finding:
            targets = entry.setdefault("targets", [])
            if not any((f["kind"], f["device"]) == (finding["kind"], finding["device"])
                       for f in targets):
                targets.append(finding)
                entry.setdefault("finding", finding)
                entry.setdefault("pending", []).append(finding)
        if not self.capacity or (not entry.get("pending") and
                                 entry["status"] not in ("local_check_failed", "unknown")):
            return
        try:
            if owned is None:
                # The grant may already have extended the allocation.
                ok, members = self.manager.slurm_mgr.get_job_nodes(verbose=False)
                if not ok or not members or host not in members:
                    entry["status"] = "unknown"
                    return
                owned = frozenset(members)
            pending = entry.get("pending")
            if not pending:
                entry["status"] = self.capacity.port.refer(host, owned, entry["ticket"])
            while pending:
                entry["status"] = self.capacity.port.refer(host, owned, entry["ticket"], pending[0])
                pending.pop(0)
            entry.pop("pending", None)
        except (OSError, ValueError, RuntimeError, KeyError):
            logger.exception("Unable to confirm site inspection request")
            entry["status"] = "unknown"
        self.dirty = True

    def review_devices(self, updates):
        if not updates or not self.capacity or getattr(
            self.capacity.port, "device_reviews", False
        ) is not True:
            return
        hosts = {item.get("host") for item in self.view.instances.values()}
        for update in updates:
            for observation in update.hardware:
                if observation.host not in hosts or observation.kind not in DEVICE_KINDS:
                    continue
                self._review(observation.host, None, dict(
                    kind=observation.kind, device=observation.device,
                    observed_ns=observation.observed_ns,
                ))

    def probe(self, hosts, now, key):
        if self.refresh or self.probe_key != key or now >= self.retry_after:
            try:
                self.resources = recheck(self.manager, hosts, self.down)
            except Exception:
                logger.exception("CM resource recheck failed")
                self.resources = Resources(unavailable=frozenset(self.down))
            for host in sorted(self.resources.check_failed & set(hosts)):
                self._review(host, self.resources.owned)
            # A new local PASS cannot settle an outstanding site inspection.
            excluded = frozenset(
                h
                for h, r in self.reviews.items()
                if (not r.get("component") or h not in hosts)
                and r["status"] not in ("NORMAL", "local_check_failed")
            )
            if excluded:
                self.resources = replace(
                    self.resources,
                    ready=self.resources.ready - excluded,
                    spares=tuple(n for n in self.resources.spares if n not in excluded),
                    unavailable=self.resources.unavailable | excluded,
                )
            self.refresh = False
            self.probe_key = key
            self.retry_after = now + float(INTERVAL_MONITOR)
        return self.resources

    def reroute(self, report):
        """Decide before a synchronized path switch, independently of CONTINUE."""
        from adapters.reroute import evaluate
        link = getattr(self, "job_link", None)
        if link and not link.sync():
            return dict(action="WAIT", reason="site_supervision", pairs=[])

        return evaluate(self, report)

    def evaluate(self):
        """Called after draining a batch, and on idle ticks for incomplete evidence."""
        link = getattr(self, "job_link", None)
        if link and not link.sync():
            return JobCommand.NONE
        if self.executor and self.executor.activated:
            # This inbox belongs to the retired generation. The new workers
            # report to a fresh inbox, even when all hosts stayed the same.
            self.reports.poll()
            self.assistance.poll()
            return JobCommand.NONE
        now = time.monotonic()
        view = self.view
        summary = view.status()
        steps = summary.get("step_evidence") or {}
        common = steps.get("common_update")
        if common != self.updated:
            self.updated = common
            self.progress_at = now
        if self.capacity and self.capacity.hold:
            self.capacity.recheck()
        if self.alarm_at is not None and common and common > self.alarm_at:
            self.alarm_at = None
        alarm = bool(view.alerts or view.pair_waits or self.alarm_at is not None)
        overdue = now - self.progress_at - float(TRAIN_NO_UPDATE_THRESHOLD)
        # Do not count a pre-timeout heartbeat (including one replayed late).
        coverage = self.inbox.coverage.status(
            view,
            since_ns=time.time_ns() - int(max(0, overdue) * 1e9) if overdue >= 0 else 0,
            max_age_s=2 * max(1, float(INTERVAL_MONITOR)),
        )
        summary["step_observation"] = coverage
        stalled = alarm and overdue >= 0 and coverage["valid"]
        unknown = bool(
            coverage["writer_failed"]
            or coverage["watermark_mismatch"]
            or (overdue >= 0 and not coverage["valid"])
        )
        hosts = tuple(view.instances.get(i, {}).get("host") for i in range(view.world))
        self.transport = (
            self.transport
            or bool(self.inbox.expected)
            or any(self.root.glob("transport-*.jsonl"))
        )
        try:
            health = self.inbox.poll_transport() if self.transport else {}
            missing = [
                r
                for r in self.inbox.expected
                if not self.inbox.offsets.get(self.root / f"transport-{r}.jsonl")
                or not (self.root / f"transport-{r}.jsonl").exists()
            ]
            if missing:
                health = dict(
                    transport="unconfirmed", performance="insufficient", missing=missing
                )
        except (OSError, ValueError):
            # Missing or truncated transport streams cannot certify delivery.
            health = {"transport": "unconfirmed", "performance": "insufficient"}
        self.runtime_updates = self.inbox.take_anomalies()
        self.review_devices(self.runtime_updates)
        repairs = health.get("repairs", [])
        pending = (
            unknown
            or alarm
            or health.get("transport") == "unconfirmed"
            or any((common or 0) <= item["step"] for item in repairs)
        )
        interrupted = bool(view.exits) or stalled
        if all(hosts) and (interrupted or set(hosts) & self.down):
            self.probe(hosts, now, "mandatory")
        elif self.probe_key == "mandatory":
            self.resources = Resources()
            self.refresh = True
            self.probe_key = None
        checkpoint = None
        if interrupted or self.down:
            checkpoint = view.candidate()
            summary["checkpoint_candidate"] = checkpoint
        conflict = bool(
            self.blocked
            or steps.get("issue")
            or {"instance_conflict", "load_order", "malformed_event", "stream_read"}
            & view.unavailable
        )
        gap = "coverage_gap" in view.unavailable
        facts = Evidence(
            hosts=hosts,
            common_update=common,
            interrupted=interrupted,
            checkpoint=checkpoint,
            replay_from=self._survivor_point(hosts),
            conflict=conflict or gap,
            awaiting_progress=pending,
            retry_through=self.inbox.retry_through,
        )
        if facts.retry_through is not None:
            summary["restart_high_water"] = facts.retry_through
        plan = decide(
            facts, self.resources if self.probe_key == "mandatory" else Resources()
        )
        if gap and not conflict and all(hosts) and plan.action == Action.WAIT:
            # A truncated communication stream does not invalidate an
            # independently supervised process exit. Keep the same hold.
            plan = replace(plan, reason="observation_gap")
        if unknown and plan.reason == "awaiting_common_update":
            plan = replace(plan, reason="step_observation_unknown")
        if self.block_reason:
            plan = Plan(Action.WAIT, self.block_reason)
        if (plan.action == Action.RESTART or plan.reason == "retry_no_progress") and (
            self.inbox.pending_evidence()
        ):
            plan = Plan(Action.WAIT, "reading_retry_evidence")
        session = self.capacity
        benefit = None
        try:
            if session:
                session.interrupted = facts.interrupted and not facts.conflict
                session.reconsider(facts)
                session.poll()
            if (not session or not session.hold) and (
                not self.executor or session.checkpoints or session.restart
            ):
                plan, benefit = consider(self, facts, health, plan, now)
            if session:
                # Registering the DP reader or the pair launcher alone cannot
                # make an arbitrary checkpoint restart executable.
                if (
                    self.executor
                    and not session.checkpoints
                    and (
                        (
                            plan.scope == "whole_job"
                            and plan.reason != "earlier_completion"
                        )
                        or (plan.missing_nodes and facts.replay_from is None)
                    )
                ):
                    plan = Plan(Action.WAIT, "missing_checkpoint_executor")
                plan = session.evaluate(facts, plan, benefit) or plan
        except (RuntimeError, OSError, ValueError, KeyError):
            req = session and (session.need or getattr(session, "move", None))
            if not req:
                raise
            logger.exception("CM could not establish the state of a pending allocation")
            proof = session.delivery or getattr(session, "grant", None)
            session.escalate(
                "handoff_unknown", req, proof or dict(status="UNCONFIRMED"), req.update
            )
            plan = Plan(Action.WAIT, session.hold["reason"])
        if session and now >= self.next_review:
            self.next_review = now + float(INTERVAL_MONITOR)
            for host, item in self.reviews.items():
                if item.get("pending") or (item["status"] == "unknown" and item.get("component")):
                    self._review(host, None, item["finding"])
                if not item.get("pending") and item["status"] in ("CHECKING", "unknown", "QUARANTINED"):
                    try:
                        result = session.port.disposition(host, item["ticket"])
                    except (OSError, RuntimeError, ValueError, KeyError):
                        result = "unknown"
                    if (
                        result in ("CHECKING", "QUARANTINED", "NORMAL", "unknown")
                        and result != item["status"]
                    ):
                        item["status"] = result
                        self.refresh = True
                        self.dirty = True
        if self.resources.owned is not None or self.reviews:
            summary["node_review"] = dict(
                outside_allocation=(
                    sorted(set(filter(None, hosts)) - self.resources.owned)
                    if self.resources.owned is not None
                    else None
                ),
                check_failed=sorted(self.resources.check_failed),
                referrals=self.reviews,
            )
        if benefit is not None:
            summary["benefit"] = benefit
        review = self.inbox.review.check(view, health)
        owner = getattr(self.inbox, "impact_owner", None)
        if owner and not self.reports.last:
            owner.progress(self.inbox, review)
        if review:
            summary["training_review"] = review
            if (
                review["state"] == "stable"
                and summary["assessment"] == "CHECK_THROUGHPUT"
            ):
                summary["assessment"] = "MONITOR"
        follow_up = self.follow_up(plan, summary, health, overdue, review)
        if follow_up:
            summary["follow_up"] = follow_up
        if session:
            self.assistance.evaluate(plan, facts, follow_up, overdue, session)
            if self.site_check:
                self.site_check.observe(session, facts, plan, review)
            pending_help = self.assistance.last
            if pending_help and pending_help.state == "open":
                summary["assistance"] = pending_help.ticket
        # A transport switch does not necessarily change the published plan.
        # Report actual interventions here, even when no capacity client exists.
        self.reports.transport(health, facts, review, follow_up)
        # A withdrawn offer must not leave a cached grant for a later offer.
        if self.probe_key not in (None, "mandatory") and (
            not benefit or benefit["verdict"] not in ("replace", "no_usable_grant")
        ):
            self.refresh = True
        key = dict(
            **self.inbox.binding,
            job=self.manager.job_name,
            **asdict(plan),
            original=list(hosts),
            mode="managed" if self.executor else "plan_only",
        )
        key["target"] = list(plan.target)
        approval = getattr(self.capacity, "approval", None)
        if approval is not None:
            key["request"] = approval["request"]
        elif self.executor and session.need and plan.scope == "pilot_dp_group":
            key["request"] = session.need.request_id
        elif (
            session
            and session.need
            and session.delivery
            and session.delivery.get("status") == "DELIVERED"
            and plan.action == Action.REPLACE
        ):
            key["request"] = session.need.request_id
        if health:
            key["transport"] = health.get("transport")
            key["training"] = health.get("training", "insufficient")
        if plan.reason == "no_authorized_spare" and facts.replay_from is not None:
            key["single_dp_shrink_feasible"] = self.dp.request["minimum"] == 0
        if plan.scope in ("whole_job", "elastic_checkpoint"):
            key["checkpoint_dir"] = str(view.checkpoint)
        if (
            self.dirty
            or follow_up != self.last_follow_up
            or coverage != self.last_coverage
            or health != getattr(self, "last_health", None)
            or benefit != self.last_benefit
            or key != self.previous
        ):
            self.dirty = False
            self.last_follow_up = follow_up
            self.last_coverage = coverage
            self.last_benefit = benefit
            self.last_health = health
            if health:
                summary["transport_health"] = health
            summary["decision"] = key
            atomic_json(self.root / "cm-status.json", summary)
        if key == self.previous:
            return JobCommand.NONE
        self.pending = key
        return JobCommand.PUBLISH_PLAN

    def follow_up(self, plan, summary, health, overdue, review):
        """A timeout transfers responsibility for checking, never ownership."""

        def item(owner, reason, what):
            return dict(owner=owner, reason=reason, next_check=what)

        if self.capacity and self.capacity.hold:
            return self.capacity.hold
        if plan.reason in USER_BLOCKERS:
            return item("user", plan.reason, "review the job before retrying unchanged")
        if plan.reason == "reading_retry_evidence":
            return item("CM", plan.reason, "finish reading the current evidence")
        if (
            self.blocked
            or plan.reason
            in (
                "no_recovery_point",
                "missing_checkpoint_executor",
                "unverified_partition",
                "reconcile_allocation",
            )
            or self.view.steps
            and self.view.steps.issue
        ):
            return item("operator", plan.reason, "verify training state and allocation")
        if overdue >= 0 and self.updated is None and not self.view.exits:
            if len(self.view.instances) < self.view.world:
                reason = "registration_incomplete"
            elif (
                self.view.steps
                and self.view.steps.expected_load is not None
                and self.view.loaded is None
            ):
                reason = "load_unconfirmed"
            else:
                reason = "first_update_unconfirmed"
            return item("operator", reason, "check supervisor, loader and step writers")
        if (
            plan.reason in ("step_observation_unknown", "observation_gap")
            or health.get("transport") == "unconfirmed"
        ):
            return item(
                "operator", "observation_gap", "inspect enabled evidence streams"
            )
        if plan.action == Action.WAIT:
            return item(
                "operator" if overdue >= 0 else "CM",
                plan.reason,
                "revalidate evidence and request",
            )
        if review and review["state"] != "stable":
            return item(
                "operator" if review["state"] in ("degraded", "insufficient") else "CM",
                review["state"],
                "check comparable work and subsequent training rate",
            )

    def publish(self):
        link = getattr(self, "job_link", None)
        if link and not link.sync():
            self.pending = None
            return
        if self.pending is None:
            return
        atomic_json(self.path, self.pending)
        self.previous = self.pending
        self.pending = None
        if self.executor:
            self.executor.dispatch()
