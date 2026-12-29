"""Watch one registered execution only while its normal decision maker is absent."""

import json
import secrets
import time
from types import SimpleNamespace

from cluster_manager.runtime.sop import atomic_json
from cluster_manager.config.global_config import (
    INTERVAL_MONITOR,
    TRAIN_NO_UPDATE_THRESHOLD,
)
from adapters.runtime import RuntimeInbox
from adapters.job_link import LINK_ERRORS, exclusive, read, members, exited
from .incidents import _key


class JobWatch:
    """The trusted site supplies the current registration and a private controller log."""

    def __init__(
        self,
        desk,
        scope,
        root,
        lookup,
        *,
        age=2 * float(INTERVAL_MONITOR),
        stall=float(TRAIN_NO_UPDATE_THRESHOLD)
    ):
        self.desk, self.scope, self.root = desk, list(scope), root
        self.job, self.attempt, self.epoch = scope
        self.key = _key(*scope)
        self.lookup, self.age, self.stall = lookup, age, stall
        self.record = desk.data.setdefault("supervision", {}).setdefault(self.key, {})
        self.inbox = None

    def observe(self, hosts):
        """No per-rank forwarding. Read the job's existing local evidence on demand."""
        if not self.inbox:
            self.inbox = RuntimeInbox(self.root, self.job, local_hardware=False)
        box, r = self.inbox, self.record
        box.poll(SimpleNamespace(publish=box.receive))
        view = box.view
        steps = view.steps
        if (
            [self.job, view.attempt, view.epoch] != self.scope
            or not steps
            or steps.issue
            or view.unavailable
            or box.failed_streams
            or len(view.instances) != view.world
            or not all(p["host"] in hosts for p in view.instances.values())
        ):
            return "unknown"
        if view.exits:
            return "interrupted"
        now = time.time_ns()
        coverage = box.coverage.status(view, since_ns=0, max_age_s=self.age)
        if not coverage["valid"] or coverage["oldest_observed_ns"] < r["since"]:
            return "unknown"
        if not steps.updated or steps.updated != steps.common:
            return "unknown"
        if steps.updated < max(r["floor"], r["common"]) or steps.samples < r["samples"]:
            return "unknown"
        if steps.updated > r["common"]:
            if steps.samples <= r["samples"]:
                return "unknown"
            before = r["samples"]
            r.update(common=steps.updated, samples=steps.samples, changed=now)
            if before:
                return "advancing"
        deadline = r["changed"] + self.stall * 1e9
        if now >= deadline:
            # Only conclude no progress when all live writers cover this interval.
            if coverage["oldest_observed_ns"] >= deadline and all(
                box.coverage.reports[i]["iteration"] == steps.latest[i][0]
                for i in range(view.world)
            ):
                return "stalled"
            return "unknown"
        return "advancing" if r.get("progress") == "advancing" else "unknown"

    def _notice(self, reason):
        r = self.record
        if reason in r["notices"]:
            return
        r["notices"].append(reason)
        self.desk._notice(
            dict(
                job=self.job,
                attempt=self.attempt,
                epoch=self.epoch,
                id=r["incident"],
                revision=len(r["notices"]),
            ),
            "operator",
            "supervision",
            dict(
                reason=reason,
                common=r["common"],
                progress=r["progress"],
                pending=self._pending(),
                action="check_manager_and_handoff",
            ),
        )

    def _lost_receipts(self):
        # A lagging site log is not evidence that no grant was made. Read
        # the execution ledger only at takeover, before offering handback.
        missing = set()
        try:
            with (self.root / "capacity.jsonl").open() as stream:
                for line in stream:
                    event = json.loads(line)
                    if event["event"] == "delivery_lost":
                        missing.add(_key(self.job, event["request"]))
                    elif event["event"] == "cancel":
                        missing.discard(_key(self.job, event["request"]))
        except FileNotFoundError:
            pass
        return sorted(missing)

    def _pending(self):
        pending = self.desk.status(self.job)["pending"]
        for kind in ("training", "help"):
            pending[kind] = [
                k
                for k in pending[kind]
                if self.desk.cases[k]["attempt"] == self.attempt
                and self.desk.cases[k]["epoch"] <= self.epoch
            ]
        return {
            k: sorted(v)
            for k, v in pending.items()
            if k in ("transfer", "training", "help", "device") and v
        }

    def _publish(self):
        self.desk.save()
        atomic_json(self.root / "duty.json", self.record["offer"])

    def poll(self, reconcile=None):
        r = self.record
        if r.get("owner") == "terminal":
            if r["offer"]["owner"] != "terminal":
                r["offer"].update(
                    owner="terminal",
                    ready=False,
                    candidate=None,
                    pending=self._pending(),
                    revisions={},
                )
                self._publish()
            return "terminal"
        now = time.time_ns()
        try:
            pulse = read(self.root / "job-link.json")
            if pulse is not None and not isinstance(pulse, dict):
                raise ValueError("malformed heartbeat")
            if pulse and pulse["scope"] != self.scope:
                return "foreign"
            fresh = (
                pulse
                and isinstance(pulse["boot"], str)
                and pulse["boot"]
                and type(pulse["active"]) is bool
                and (pulse.get("common") is None or type(pulse["common"]) is int)
                and 0 <= now - pulse["observed_ns"] <= self.age * 1e9
            )
        except (ValueError, KeyError, TypeError, OSError):
            pulse, fresh = None, False
        if (
            fresh
            and pulse.get("active")
            and (not r or r["owner"] == pulse["boot"] and r["owner"] != "site")
        ):
            self.inbox = None
            return "job"
        if not r or r["owner"] != "site":
            # A lost final reply must be repairable without reopening the incident.
            if (
                r
                and fresh
                and pulse["boot"] == r["owner"]
                and pulse.get("accepted") == r["offer"]["token"]
            ):
                self._publish()
                return "job"
            if not r and not pulse and not (self.root / "job-link.json").exists():
                return "unregistered"
            r.clear()
            r.update(
                scope=self.scope,
                owner="site",
                incident=secrets.token_hex(8),
                since=now,
                changed=now,
                common=0,
                samples=0,
                notices=[],
                floor=(
                    pulse.get("common")
                    if pulse and type(pulse.get("common")) is int
                    else 0
                ),
                progress="unknown",
                outcome="observing",
            )
            self.inbox = None
        try:
            hosts = members(self.scope, self.lookup)
            r["progress"] = self.observe(hosts)
        except LINK_ERRORS:
            hosts, r["progress"] = [], "unknown"
        if "lost" not in r:
            try:
                r["lost"] = self._lost_receipts()
            except LINK_ERRORS:
                hosts = []
                self._notice("verify_handoff")
        self._notice("manager_unavailable")
        if r["progress"] in ("interrupted", "stalled"):
            self._notice(r["progress"])
        pending = self._pending()
        unreported = set(r.get("lost", ())) - self.desk.transfers.keys()
        ready = (
            bool(hosts)
            and not pending.get("transfer")
            and not unreported
            and r["outcome"] != "confirmed"
        )
        if unreported:
            self._notice("verify_handoff")
        if pending.get("transfer") and hosts:
            with exclusive(self.root) as fenced:
                if fenced and reconcile:
                    try:
                        r["outcome"] = reconcile(
                            self.desk, self.scope, self.root, hosts
                        )
                    except LINK_ERRORS:
                        r["outcome"] = "review"
                    if r["outcome"] == "review":
                        self._notice("verify_handoff")
        # Keep the floor fixed while a new writer catches up. Rotate the offer
        # if the live allocation or any outstanding obligation has changed.
        revisions = {
            k: self.desk.cases[k]["revision"]
            for k in pending.get("training", []) + pending.get("help", [])
        }
        basis = dict(
            scope=self.scope,
            hosts=hosts,
            ready=ready,
            pending=pending,
            revisions=revisions,
            candidate=pulse["boot"] if fresh and not pulse["active"] else None,
            exits=exited(self.inbox.view) if r["progress"] == "interrupted" else [],
        )
        offer = r.get("offer")
        if not offer or any(offer[k] != v for k, v in basis.items()):
            offer = r["offer"] = dict(
                **basis,
                owner="site",
                token=secrets.token_hex(16),
                floor=max(r["common"], r["floor"])
            )
        elif (
            ready
            and offer["candidate"]
            and pulse.get("accepted") == offer["token"]
            and (r["progress"] in ("advancing", "stalled") or offer["exits"])
            and (pulse.get("common") or 0) >= offer["floor"]
        ):
            with exclusive(self.root) as free:
                try:
                    valid = (
                        not free
                        and members(self.scope, self.lookup) == hosts
                        and pulse == read(self.root / "job-link.json")
                        and 0 <= time.time_ns() - pulse["observed_ns"] <= self.age * 1e9
                    )
                except LINK_ERRORS:
                    valid = False
                if valid:
                    r["owner"] = offer["owner"] = pulse["boot"]
                    r["returned"] = now
        self._publish()
        return "site" if r["owner"] == "site" else "job"
