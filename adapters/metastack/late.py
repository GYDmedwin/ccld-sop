"""Site-side continuation of a device referral after the reporting allocation ended."""

from pathlib import Path
import secrets
import time
from types import SimpleNamespace

from adapters.job_link import members, read
from ccld_sop.runtime import HardwareEvidence
from adapters.runtime import RuntimeInbox, DEVICE_KINDS
from .health import _finding, _node, _targets, _ticket, _read
from .incidents import _key, _scope
from .operations import SiteReview


class LateEvidence:
    """Register once while held. Reuse the old inbox only on a late signal."""

    def __init__(self, desk, scope, root):
        self.desk, self.scope, self.root = desk, tuple(scope), Path(root)
        self.archive = desk.data.setdefault("evidence", {})
        self.key = _key(*scope)
        self.box = None

    @property
    def record(self):
        saved = self.archive[self.key]
        if saved["scope"] != list(self.scope) or saved["root"] != str(
            self.root.resolve()
        ):
            raise ValueError("foreign execution")
        return saved

    def register(self, lookup):
        hosts = members(self.scope, lookup)
        if self.key in self.archive:
            if self.record["hosts"] != hosts or "end" in self.record:
                raise ValueError("retired or changed registration")
            return
        self.archive[self.key] = dict(
            scope=list(self.scope),
            root=str(self.root.resolve()),
            hosts=hosts,
            start=time.time_ns(),
            findings={},
        )
        self.desk.save()

    def seal(self, lookup, case):
        """Last check before release. The old Job cannot extend this time bound."""
        rec = self.record
        end = time.time_ns()
        if "end" in rec or _scope(self.desk.cases[case]) != self.scope:
            raise ValueError("wrong operation")
        if not set(rec["hosts"]) <= set(members(self.scope, lookup)):
            raise ValueError("membership already changed")
        rec.update(end=end, case=case)
        self.desk.save()

    def collect(self):
        """An event replay may generate new IDs. Deduplicate at the device sample."""
        rec = self.record
        if "end" not in rec:
            raise ValueError("unsealed execution")
        if self.box is None:
            self.box = RuntimeInbox(self.root, self.scope[0], local_hardware=False)
        box = self.box
        if (box.view.attempt, box.view.epoch) != self.scope[1:]:
            raise ValueError("wrong runtime registration")
        box.poll(SimpleNamespace(publish=box.receive))
        changes = box.take_anomalies()
        if box.view.unavailable or box.failed_streams:
            raise ValueError("incomplete evidence")
        observations = [item for update in changes for item in update.hardware]
        # A formerly active Job may already have consumed a runtime event
        # but failed to transfer it before the allocation changed.
        status = read(self.root / "cm-status.json") or {}
        if (status.get("attempt"), status.get("epoch")) == self.scope[1:]:
            reviews = status.get("node_review", {}).get("referrals", {})
            for host, review in reviews.items():
                for finding in review.get("pending", []):
                    observations.append(HardwareEvidence(host=host, **finding))
        for item in observations:
            if (
                item.kind not in DEVICE_KINDS
                or item.host not in rec["hosts"]
                or not rec["start"]
                <= (item.since_ns or item.observed_ns)
                <= item.observed_ns
                <= rec["end"]
            ):
                continue
            observation = dict(
                kind=item.kind, device=item.device, observed_ns=item.observed_ns
            )
            key = item.host + _finding(observation)
            if key not in rec["findings"]:
                rec["findings"][key] = dict(host=item.host, observation=observation)
        self.desk.save()
        return rec["findings"]

    def route(self, site, jobs):
        """On a signal, resolve the live owner from the desk's existing registrations."""
        registered = {}
        for scope, (directory, lookup) in jobs.items():
            for host in members(scope, lookup):
                if host in registered:
                    raise ValueError("ambiguous current owner")
                registered[host] = (scope, directory, lookup)
        receipts = {}
        for key, f in self.record["findings"].items():
            receipts[key] = self.refer(site, key, holder=registered.get(f["host"]))
        return receipts

    def refer(self, site, key, *, holder=None):
        """holder is the site's current (scope, directory, lookup), or None for idle."""
        site.isolate()
        rec = self.record
        f = rec["findings"][key]
        name = f["host"]
        case = self.desk.cases[rec["case"]]
        if not self.desk._ended(case):
            transfer = self.desk.transfers.get(_key(self.scope[0], case["id"]), {})
            if transfer.get("source") != name or not transfer.get("released"):
                raise ValueError("missing release evidence")
        if f.get("linked"):
            return f["linked"]
        origin = self.scope[0]
        current = "0"
        if holder:
            scope, directory, lookup = holder
            if tuple(scope) == self.scope or name not in members(scope, lookup):
                raise ValueError("stale holder")
            current = scope[0]
        node = _node(site, name)
        existing = _ticket(node)
        if existing and _read(node, existing)[0] not in ("NORMAL", "READY"):
            ticket = existing
        else:
            ticket = f.get("ticket") or secrets.token_hex(8)
        f["ticket"] = ticket
        self.desk.save()
        hint = _finding(f["observation"])
        site.run(
            "scontrol",
            "update",
            "NodeName=" + name,
            f"Comment=SOP2:LATE:{origin}:{current}:{ticket}" + hint,
        )
        node = _node(site, name)
        if not _read(node, ticket) or not any(
            r["device"] == (f["observation"]["device"] or "-")
            and r["kind"] == f["observation"]["kind"]
            for r in _targets(node)
        ):
            raise ValueError("missing targeted review")
        if holder:
            if name not in members(scope, lookup):
                raise ValueError("membership changed during referral")
            question = read(directory / "question.json")
            if (
                question
                and question.get("host")
                and question.get("case") != "device-" + ticket
            ):
                raise ValueError("outstanding site question")
            f["holder"] = list(scope)
            SiteReview("device-" + ticket).revise(1, {tuple(scope): (directory, name)})
        owner = current if holder else origin
        f["linked"] = _key(owner, ticket)
        self.desk.save()
        return f["linked"]

    def feedback(self, key, jobs):
        """Retire only the matching usage question. Device review stays open."""
        f = self.record["findings"][key]
        if f.get("answer"):
            return f["answer"]
        scope = tuple(f["holder"])
        directory, lookup = jobs[scope]
        review = SiteReview("device-" + f["ticket"])
        review.revision = 1
        review.targets = {scope: (directory, f["host"])}
        fact = review.status(scope, lookup)
        if fact["allocation"] == "held" and fact["progress"] in (
            "advanced",
            "interrupted",
        ):
            f["answer"] = fact
            self.desk.save()
            review.revise(2, {})
        return fact
