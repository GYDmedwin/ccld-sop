"""Single site consumer for the private controller. No scheduling authority.

The controller's accepted records are the input. One atomic snapshot holds
the log cursor, outstanding obligations and notification receipts together.
A training confirmation cannot certify a handoff or a device.
"""

from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import subprocess

from cluster_manager.runtime.sop import atomic_json
from ccld_sop.impact import USER_BLOCKERS
from .operations import SiteReview, parse_help


def _key(*parts):
    return "/".join(map(str, parts))


def _scope(row):
    return (row["job"], row["attempt"], row["epoch"])


def _user_blocker(row):
    # A pending handoff still belongs to the site, whatever the job reports.
    return row.get("reason") in USER_BLOCKERS and not row.get("request")


class IncidentDesk:
    def __init__(self, directory):
        self.root = Path(directory)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.file = self.root / "desk.json"
        self.data = (
            json.loads(self.file.read_text())
            if self.file.exists()
            else dict(
                offset=0,
                cases={},
                deliveries={},
                revisions={},
                transfers={},
                devices={},
                terminal={},
            )
        )
        self.cases = self.data["cases"]
        self.deliveries = self.data["deliveries"]
        self.transfers = self.data["transfers"]
        self.devices = self.data["devices"]

    def save(self):
        atomic_json(self.file, self.data)

    def _notice(self, row, channel, kind, text, native=None):
        key = _key(*_scope(row), row["id"], row["revision"], channel, kind)
        # Do not retry an obsolete impact after a newer result was dispatched.
        self._cancel_pending(row, {kind})
        self.deliveries.setdefault(
            key,
            dict(
                job=row["job"],
                scope=list(_scope(row)),
                reference=row["id"],
                revision=row["revision"],
                channel=channel,
                kind=kind,
                text=text,
                route="slurm" if native == 0 else "pending",
                native_rc=native,
            ),
        )

    def _cancel_pending(self, row, kinds, *, include_current=False):
        through = row["revision"] if include_current else row["revision"] - 1
        for n in self.deliveries.values():
            if (
                n["route"] == "pending"
                and n["kind"] in kinds
                and tuple(n["scope"]) == _scope(row)
                and n["reference"] == row["id"]
                and n["revision"] <= through
            ):
                n["route"] = "superseded"

    def _impact(self, job, fields):
        _, _, payload = fields["record"].split(":", 2)
        (
            run,
            epoch,
            rev,
            stamp,
            op,
            action,
            result,
            basis,
            common,
            rate,
            loss,
            rail,
            check,
            *cursor,
        ) = payload.split("/")
        high, previous = cursor or (None, "-")
        return dict(
            job=job,
            attempt=run,
            epoch=int(epoch),
            revision=int(rev),
            observed_ns=int(stamp),
            id=op,
            action=action,
            result=result,
            basis=int(basis),
            common=None if common == "-" else int(common),
            performance=rate,
            loss_bp=None if loss == "-" else int(loss),
            check=check,
            high_water=int(high) if high else None,
            previous=None if previous == "-" else previous,
        )

    def _impact_text(self, r):
        what = {
            "reroute": "switching network paths",
            "restart": "restarting on the same nodes",
            "replace": "replacing a node",
            "shrink": "reducing worker count",
        }[r["action"]]
        if r["result"] == "unconfirmed":
            return f"Training progress after {what} is unconfirmed. Operations will verify it."
        text = f"Training resumed after {what}. Confirmed update {r['common']}."
        if r.get("high_water") is not None:
            state = (
                "Caught up to" if r["common"] >= r["high_water"] else "Replaying up to"
            )
            text += f" Loaded step {r['basis']}. {state} step {r['high_water']}."
        elif r["action"] != "reroute":
            text += f" Loaded step {r['basis']}. Some steps may be repeated."
        if r["performance"] == "degraded":
            text += f" Throughput fell by at least {r['loss_bp']/100:.2f}% in the measured windows."
        elif r["performance"] == "stable":
            text += " Throughput is back within range."
        else:
            text += " Throughput has not yet been verified."
        return text + " No user action is needed."

    def _settle_user(self, row):
        # An ended job cannot be restarted in this run. A failure still warrants
        # delivering the reason, even if the terminal hook beats the inbox.
        row["resolution"] = "verified_end"
        final = self.data["terminal"][_key(row["job"], row["attempt"])]
        if final["outcome"] != "failed":
            self._cancel_pending(row, {"intervention"}, include_current=True)

    def _help(self, row, previous):
        if row["state"] == "withdrawn":
            if row.get("request") or not previous:
                raise ValueError("invalid withdrawal")
            if previous.get("request"):
                if not self._unused(previous):
                    raise ValueError("unsettled handoff")
                row["retired_request"] = previous["request"]
                if "review" in previous:
                    row["review"] = previous["review"]
            self._cancel_pending(
                row, {"review", "checkpoint", "authorization", "intervention"}
            )
            row["resolution"] = "withdrawn"
            return
        if _user_blocker(row):
            self._cancel_pending(
                row, {"review", "checkpoint", "authorization", "blocked"}
            )
            if not previous or previous["reason"] != row["reason"]:
                why = (
                    "The job reported conflicting execution requirements."
                    if row["reason"] == "unchanged_input_conflict"
                    else "The retry made no verified progress beyond the previous run."
                )
                step = (
                    f" Last confirmed update {row['common']}."
                    if row["common"] is not None
                    else ""
                )
                self._notice(
                    row,
                    "user",
                    "intervention",
                    f"Automatic restart stopped. {why}{step} "
                    "Review the job logs and inputs before retrying.",
                )
            # The notice requests action without claiming an unknown root cause.
            # A later progress check must not send the generic no-action message.
            row["announced"] = True
            if self._ended(row):
                self._settle_user(row)
            return
        self._cancel_pending(row, {"intervention"})
        prior = self.cases.get(_key(*_scope(row), "IMPACT", row["request"]))
        if (not previous or previous["reason"] != row["reason"]) and not (
            prior and prior["result"] == "unconfirmed" or self._verified_help(row)
        ):
            self._notice(
                row,
                "operator",
                "review",
                dict(
                    reason=row["reason"],
                    progress=row["progress"],
                    common=row["common"],
                    request=row["request"],
                    ticket=row["ticket"],
                    action="verify_handoff" if row["request"] else "verify_training",
                ),
            )
        self._interruption(row)

    def _interruption(self, r):
        if r["progress"] != "interrupted" or r.get("announced"):
            return
        # Replanning can open a different ticket during one interruption.
        # Only a confirmed resumption separates it from the prior alert.
        if any(
            old.get("retired_request")
            and old.get("announced")
            and _scope(old) == _scope(r)
            and not any(self._continued(old, a) for a in self.cases.values())
            for old in self.cases.values()
        ):
            return
        if r["request"]:
            op = self.cases.get(_key(*_scope(r), "IMPACT", r["request"]))
            if op and op["result"] in ("unconfirmed", "resumed"):
                return
        step = (
            f" Last confirmed update {r['common']}." if r["common"] is not None else ""
        )
        self._notice(
            r,
            "user",
            "blocked",
            "Training is interrupted."
            + step
            + " The site is checking the incident. No user action is needed yet.",
        )
        r["announced"] = True

    def _accept(self, kind, f):
        job = f["job"]
        if kind == "HELP":
            row = asdict(parse_help(job, f["record"]))
            row["id"] = row["ticket"]
        else:
            row = self._impact(job, f)
        scope = _scope(row)
        stream = _key(*scope, kind)
        if row["revision"] <= self.data["revisions"].get(stream, 0):
            return
        self.data["revisions"][stream] = row["revision"]
        key = _key(stream, row["id"])
        previous = self.cases.get(key)
        row["kind"] = kind
        if previous:
            self._retire(previous)
            for name in (
                "owner",
                "announced",
                "first",
                "caught_at",
                "advanced_at",
                "resolved_by",
            ):
                if name in previous:
                    row[name] = previous[name]
        self.cases[key] = row
        if kind == "HELP":
            self._help(row, previous)
        else:
            if row["result"] == "resumed":
                self._cancel_pending(row, {"review", "checkpoint", "authorization"})
                if row.get("high_water") is not None:
                    row.setdefault("first", row["common"])
                    if row["common"] >= row["high_water"]:
                        row.setdefault("caught_at", row["common"])
                        if row["common"] > row["high_water"]:
                            row.setdefault("advanced_at", row["common"])
                        if row["performance"] == "stable":
                            self._resolve_earlier(row)
                for h in self.cases.values():
                    if (
                        h["kind"] == "HELP"
                        and h.get("announced")
                        and self._continued(h, row)
                    ):
                        for item in self.deliveries.values():
                            if (
                                item["route"] == "pending"
                                and item["kind"] == "blocked"
                                and item["reference"] == h["ticket"]
                                and tuple(item["scope"]) == scope
                            ):
                                item["route"] = "superseded"
            if f["notify"] == "1":
                self._notice(
                    row, "user", "impact", self._impact_text(row), int(f["rc"])
                )
            if row["result"] == "unconfirmed":
                # The job can also send HELP with this exact request.
                if not any(
                    h.get("request") == row["id"] and _scope(h) == scope
                    for h in self.cases.values()
                ):
                    self._notice(
                        row,
                        "operator",
                        "review",
                        dict(
                            reason=row["check"],
                            request=row["id"],
                            action="verify_training",
                        ),
                    )

    def _resolve_earlier(self, row):
        # A replacement may end a previous degradation. Keep both measurements
        # and their individual delivery histories. Never waive device checks.
        while row.get("previous"):
            candidates = [
                self.cases.get(
                    _key(row["job"], row["attempt"], epoch, "IMPACT", row["previous"])
                )
                for epoch in (row["epoch"], row["epoch"] - 1)
            ]
            matches = [
                x
                for x in candidates
                if x
                and x["result"] == "resumed"
                and not x.get("resolved_by")
                and x["observed_ns"] < row["observed_ns"]
                and (x.get("high_water") or 0) <= row["high_water"]
            ]
            if len(matches) != 1:
                break
            prior = matches[0]
            prior["resolved_by"] = row["id"]
            for item in self.deliveries.values():
                if (
                    item["route"] == "pending"
                    and item["kind"] == "impact"
                    and tuple(item["scope"]) == _scope(prior)
                    and item["reference"] == prior["id"]
                ):
                    item["route"] = "superseded"
            row = prior

    def consume(self, line):
        """Only consume the site's dedicated private slurmctld log."""
        match = re.search(
            r"(?:^|\] )SOP_SITE (HELP|IMPACT|DEVICE|RESOURCE|RELEASE|RETURN) (.+)$",
            line,
        )
        if not match:
            return
        kind, record = match.groups()
        fields = dict(part.split("=", 1) for part in record.split())
        job = fields["job"]
        if not job.isdecimal():
            raise ValueError("invalid native job")
        if kind in ("HELP", "IMPACT"):
            self._accept(kind, fields)
        elif kind == "DEVICE":
            key = _key(job, fields["ticket"])
            previous = self.devices.get(key, {})
            if previous.get("node", fields["node"]) != fields["node"]:
                raise ValueError("mismatched device ticket")
            previous.update(fields)
            self.devices[key] = previous
        else:
            key = _key(job, fields["request"])
            item = self.transfers.get(key, {})
            if kind == "RESOURCE":
                if item and (
                    item["source"] != fields["source"]
                    or item.get("target") != fields.get("target")
                    or item["status"] != fields["status"]
                    and item["status"] != "DELIVERED"
                ):
                    raise ValueError("conflicting handoff record")
                item.update(fields)
                self.transfers[key] = item
            elif kind == "RETURN":
                # Native completion plus observation of the uncommitted node
                # idle settles ownership. It is never proof of activation.
                if (
                    item.get("status") == "DELIVERED"
                    and item.get("target") == fields["node"]
                ):
                    item["returned"] = True
            elif (
                fields["node"] == item.get("source")
                and item.get("status") == "VERIFIED"
            ):
                item["released"] = True

    def poll(self, log, *, jobs=None):
        """Resume at a complete record. Do not silently skip a replaced log."""
        with Path(log).open("rb") as stream:
            st = os.fstat(stream.fileno())
            if (
                self.data.setdefault("inode", st.st_ino) != st.st_ino
                or st.st_size < self.data["offset"]
            ):
                raise RuntimeError("reconcile controller log before continuing")
            stream.seek(self.data["offset"])
            while True:
                line = stream.readline()
                if not line.endswith(b"\n"):
                    break
                if b"SOP_SITE " in line:
                    self.consume(line.decode())
                self.data["offset"] = stream.tell()
        self.save()
        if jobs:
            for key, row in self.cases.items():
                if (
                    row.get("reason") == "invalidated_request"
                    and not row.get("owner")
                    and not row.get("resolution")
                    and _scope(row) in jobs
                ):
                    self.review_job(key, row["revision"], *jobs[_scope(row)])

    def _unused(self, row):
        t = self.transfers.get(_key(row["job"], row["request"]), {})
        return t.get("status") == "NO_CAPACITY"

    def review_job(self, key, revision, directory, lookup, *, actor=None, proof=None):
        """Return an unused-request fact. Only the Job can decide what to do next."""
        row = self.cases[key]
        if (
            row["kind"] != "HELP"
            or row.get("resolution")
            or self._ended(row)
            or row["revision"] != revision
            or not row["request"]
            or row["progress"] == "advanced"
            or not self._unused(row)
            or row["reason"] != "invalidated_request"
            and not row["reason"].startswith("capacity_")
        ):
            return False
        if actor or row.get("owner") or row["reason"] != "invalidated_request":
            if not actor or actor != row.get("owner") or not proof:
                return False
        scope = _scope(row)
        try:
            bound, members = lookup(row["job"])
            if (
                bound != scope
                or not isinstance(members, (list, set, tuple, frozenset))
                or not members
                or not all(isinstance(h, str) and h for h in members)
            ):
                return False
            fact = dict(
                job=row["job"],
                attempt=row["attempt"],
                epoch=row["epoch"],
                ticket=row["ticket"],
                revision=revision,
                request=row["request"],
                status="NO_CAPACITY",
                allocation=sorted(members),
            )
            path = Path(directory) / "recheck.json"
            if row.get("review", {}).get("fact") == fact and path.is_file():
                return True
            atomic_json(path, fact)
        except (
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
        ):
            return False
        row["review"] = dict(actor=actor, proof=proof, fact=fact)
        self.save()
        return True

    def deliver(self, send):
        """The site sink accepts an idempotency key. No receipt implies human action."""
        for key, item in self.deliveries.items():
            if item["route"] != "pending":
                continue
            try:
                route = send(key, item.copy())
            except (OSError, RuntimeError, subprocess.SubprocessError):
                continue
            if route in ("slurm", "inbox"):
                item["route"] = route
                self.save()

    @staticmethod
    def _retire(row):
        """The site is the single writer. Retire only its exact outstanding question."""
        issued = row.get("question")
        if not issued:
            return
        from adapters.inspection import Question

        path = Path(issued["directory"]) / "question.json"
        expected = Question(
            row["ticket"], row["revision"], *_scope(row), issued["host"]
        )
        try:
            current = Question(**json.loads(path.read_text()))
            if current == expected:
                atomic_json(path, dict(asdict(current), host=None))
        except (FileNotFoundError, TypeError, ValueError):
            pass
        row.pop("question")

    def check_progress(self, key, directory, host, lookup):
        """Optional one-job query. Reuse the existing versioned question protocol."""
        row = self.cases[key]
        if (
            row["kind"] != "HELP"
            or row.get("resolution")
            or self._ended(row)
            or row["progress"] != "unconfirmed"
        ):
            return
        scope = _scope(row)
        try:
            bound, members = lookup(scope[0])
            if bound != scope or host not in members:
                return
            # The same private file can carry a site maintenance question.
            path = Path(directory) / "question.json"
            issued = dict(directory=str(Path(directory).resolve()), host=host)
            if row.get("question", issued) != issued:
                return
            if path.exists():
                from adapters.inspection import Question

                current = Question(**json.loads(path.read_text()))
                if current.host and current != Question(
                    row["ticket"], row["revision"], *scope, host
                ):
                    return
        except (
            KeyError,
            TypeError,
            OSError,
            RuntimeError,
            ValueError,
            subprocess.SubprocessError,
        ):
            return
        review = SiteReview(row["ticket"])
        if "question" not in row:
            row["question"] = issued
            self.save()
        review.revise(row["revision"], {scope: (Path(directory), host)})
        answer = review.status(scope, lookup)
        if answer["progress"] != "unconfirmed":
            row["progress"] = answer["progress"]
            row["common"] = answer["common"]
            self._retire(row)
            self._interruption(row)
            self.save()

    def confirm_end(self, scope, outcome, proof):
        """Trusted site hook after the Job's final result has been verified."""
        if outcome not in ("completed", "failed", "cancelled") or not proof:
            raise ValueError("missing terminal evidence")
        job, run, epoch = scope
        epochs = [
            row["epoch"] for row in self.cases.values() if _scope(row)[:2] == (job, run)
        ]
        watches = [
            w for w in self.data.get("supervision", {}).values()
            if w and w["scope"][:2] == [job, run]
        ]
        epochs.extend(w["scope"][2] for w in watches)
        if not epochs or epoch < max(epochs):
            raise ValueError("unregistered attempt")
        key = _key(job, run)
        final = dict(epoch=epoch, outcome=outcome, proof=proof)
        if key in self.data["terminal"] and self.data["terminal"][key] != final:
            raise ValueError("conflicting terminal evidence")
        self.data["terminal"][key] = final
        for w in watches:
            w["owner"] = "terminal"
        for row in self.cases.values():
            if self._ended(row):
                self._retire(row)
                if _user_blocker(row) and not row.get("resolution"):
                    self._settle_user(row)
        self.save()

    def _ended(self, row):
        final = self.data["terminal"].get(_key(row["job"], row["attempt"]))
        return final and final["epoch"] >= row["epoch"]

    def accept_device(self, notice, actor):
        """Record the existing site repair handoff. It never changes admission."""
        name, ticket = notice["node"], notice["ticket"]
        matches = [
            r
            for r in self.devices.values()
            if (r["node"], r["ticket"]) == (name, ticket)
        ]
        if not actor or len(matches) != 1:
            raise ValueError("unbound inspection")
        row = matches[0]
        if row.get("owner", actor) != actor or row["state"] not in (
            "CHECKING",
            "QUARANTINED",
        ):
            raise ValueError("inactive or foreign inspection")
        row.update(owner=actor, action=notice["action"])
        self.save()

    def check_devices(self, lookup):
        """A test PASS under an independent drain settles only this referral."""
        for row in self.devices.values():
            if (
                row["state"] == "NORMAL"
                and row["drain"] == "1"
                and not row.get("checked")
            ):
                node = lookup(row["node"])
                expected = "SOP2/NORMAL/0/" + row["ticket"]
                if node.get("NodeName") != row["node"] or not (
                    node.get("Comment", "") == expected
                    or node.get("Comment", "").startswith(expected + "/")
                ):
                    continue
                if node.get("State") == "IDLE":
                    row["checked"] = "undrained"
                elif (
                    node.get("State") == "IDLE+DRAIN"
                    and node.get("Reason")
                    and node["Reason"] != "sop-" + row["ticket"]
                ):
                    row["checked"] = "independent_maintenance"
        self.save()

    @staticmethod
    def _settled(t):
        return (
            t.get("status") == "NO_CAPACITY"
            or t.get("status") == "DELIVERED"
            and t.get("returned")
            or t.get("status") == "VERIFIED"
            and (t["source"] == "-" or t.get("released"))
        )

    def _verified_help(self, row):
        if row.get("reason") != "unconfirmed_completion":
            return False
        t = self.transfers.get(_key(row["job"], row.get("request")), {})
        impact = self.cases.get(_key(*_scope(row), "IMPACT", row.get("request")), {})
        return (
            t.get("status") == "VERIFIED"
            and self._settled(t)
            and (row["progress"] == "advanced" or impact.get("result") == "resumed")
        )

    @staticmethod
    def _continued(h, a):
        return (
            a["kind"] == "IMPACT"
            and _scope(a) == _scope(h)
            and (not h["request"] or h["request"] == a["id"])
            and a["result"] == "resumed"
            and a["observed_ns"] > h["observed_ns"]
        )

    def claim(self, key, revision, actor):
        """A site operator accepts a specific open revision, never a new grant."""
        row = self.cases[key]
        if (
            (row["kind"] != "HELP" and row.get("result") != "unconfirmed")
            or row["revision"] != revision
            or not actor
            or row.get("owner", actor) != actor
            or row.get("resolution")
            or self._verified_help(row)
        ):
            raise ValueError("inactive or foreign assignment")
        row["owner"] = actor
        self.save()

    def operator(self, key, revision, actor, action, proof=None):
        row = self.cases[key]
        if (
            not actor
            or row.get("owner") != actor
            or (row["kind"] == "IMPACT" and row["result"] != "unconfirmed")
            or row["revision"] != revision
            or row.get("resolution")
            or self._verified_help(row)
            or not proof
        ):
            raise ValueError("require current assignment and evidence")
        if action in ("checkpoint", "authorization"):
            if self._ended(row):
                raise ValueError("job has ended")
            what = {
                "checkpoint": "a trusted checkpoint",
                "authorization": "approval for a change beyond the current allocation",
            }[action]
            self._notice(
                row,
                "user",
                action,
                f"Operations needs {what} to proceed. Contact the site team.",
            )
            row["requested"] = dict(action=action, proof=proof)
        elif action == "resolved":
            if row.get("request"):
                t = self.transfers.get(_key(row["job"], row["request"]), {})
                if not self._settled(t):
                    raise ValueError("check resource ownership first")
            if not (
                row.get("progress") == "advanced"
                or self._ended(row)
                or row["kind"] == "HELP"
                and any(self._continued(row, a) for a in self.cases.values())
            ):
                raise ValueError("training outcome still unconfirmed")
            row["resolution"] = dict(actor=actor, proof=proof)
            self._retire(row)
        else:
            raise ValueError("unknown operator action")
        self.save()

    def case_status(self, key):
        """Follow exact references only. Independent issues can outlive a case."""
        row = self.cases[key]
        job = row["job"]
        # A later operation can settle the earlier training impact while its
        # own release is still outstanding. Query both through the original ID.
        links = {}
        for k, item in self.cases.items():
            if (item["job"], item["attempt"]) != (job, row["attempt"]):
                continue
            targets = []
            if item["kind"] == "HELP" and item.get("request"):
                targets.append(_key(*_scope(item), "IMPACT", item["request"]))
            if item.get("previous"):
                for epoch in (item["epoch"], item["epoch"] - 1):
                    prev = _key(job, row["attempt"], epoch, "IMPACT", item["previous"])
                    if self.cases.get(prev, {}).get("resolved_by") == item["id"]:
                        targets.append(prev)
            for target in targets:
                links.setdefault(k, set()).add(target)
                links.setdefault(target, set()).add(k)

        related, todo = set(), [key]
        while todo:
            current = todo.pop()
            if current not in related:
                related.add(current)
                todo.extend(links.get(current, ()))
        included = set(related)
        references = set()
        for k in related:
            item = self.cases.get(k)
            if item:
                included.add(_key(*_scope(item)))
                references.add((_scope(item), item["id"]))
                request = item.get("request") if item["kind"] == "HELP" else item["id"]
                if request:
                    transfer = _key(job, request)
                    included.add(transfer)
                    ticket = self.transfers.get(transfer, {}).get("ticket")
                    if ticket:
                        included.add(_key(job, ticket))
        for rec in self.data.get("evidence", {}).values():
            if rec.get("case") in related:
                included.update(self._device_links(rec))
        included.update(
            k
            for k, n in self.deliveries.items()
            if (tuple(n["scope"]), n["reference"]) in references
        )
        pending = {
            d: [k for k in items if k in included]
            for d, items in self.status(job)["pending"].items()
        }
        return dict(closed=not any(pending.values()), pending=pending)

    @staticmethod
    def _device_pending(device):
        return not device or not (
            device["state"] in ("NORMAL", "READY")
            and (device["drain"] == "0" or device.get("checked"))
        )

    @staticmethod
    def _device_links(rec):
        for key, f in rec["findings"].items():
            yield f.get("linked",key)

    def status(self, job):
        """Summarize only obligations that actually arose, keeping their references."""
        pending = dict(training=[], help=[], transfer=[], device=[], dispatch=[])
        for key, r in self.cases.items():
            if r["job"] != job:
                continue
            if r["kind"] == "HELP":
                if not r.get("resolution") and not self._verified_help(r):
                    pending["help"].append(key)
                if (
                    r.get("announced")
                    and r["progress"] != "advanced"
                    and not self._ended(r)
                    and not any(self._continued(r, a) for a in self.cases.values())
                ):
                    pending["training"].append(key)
            elif (
                not self._ended(r)
                and not r.get("resolved_by")
                and (
                    r["result"] != "resumed"
                    or r["performance"] == "degraded"
                    or (
                        r["performance"] == "pending"
                        and _key(*_scope(r)) in self.data.get("supervision", {})
                    )
                    or (
                        r.get("high_water") is not None
                        and ("caught_at" not in r or r["performance"] == "pending")
                    )
                )
            ):
                pending["training"].append(key)
        for key, t in self.transfers.items():
            if t["job"] == job and not self._settled(t):
                pending["transfer"].append(key)
        for key, d in self.devices.items():
            if d["job"] == job and self._device_pending(d):
                pending["device"].append(key)
        for rec in self.data.get("evidence", {}).values():
            if rec["scope"][0] != job:
                continue
            for key in self._device_links(rec):
                d = self.devices.get(key)
                if key not in pending["device"] and self._device_pending(d):
                    pending["device"].append(key)
        for key, n in self.deliveries.items():
            if n["job"] == job and n["route"] == "pending":
                pending["dispatch"].append(key)
        for key, watch in self.data.get("supervision", {}).items():
            if watch.get("owner") == "site" and watch["scope"][0] == job:
                pending.setdefault("supervision", []).append(key)
        observed = any(
            w and w["scope"][0] == job for w in self.data.get("supervision", {}).values()
        ) or any(
            r["job"] == job
            for table in (self.cases, self.devices, self.transfers)
            for r in table.values()
        )
        return dict(
            observed=observed,
            closed=observed and not any(pending.values()),
            pending=pending,
        )


class SiteInbox:
    """Use the private Slurm route first, with a durable site-local fallback.

    These files are private site mailboxes, not proof that a human read them.
    """

    def __init__(self, site, directory):
        self.site, self.root = site, Path(directory)

    def __call__(self, key, notice):
        import hashlib

        self.site.isolate()
        job = notice["job"]
        if notice["channel"] == "user" and notice["native_rc"] is None:
            try:
                row = self.site.fields(
                    self.site.run("scontrol", "-o", "show", "job", job)
                )
                if (
                    row.get("JobId") == job
                    and row.get("Restarts") == "0"
                    and row.get("JobState") == "RUNNING"
                    and row.get("SystemComment", "").startswith("SOP3:HELP:")
                ):
                    current = parse_help(
                        job, row["SystemComment"].split()[0], tuple(notice["scope"])
                    )
                    if (
                        current.state == "open"
                        and current.ticket == notice["reference"]
                        and current.revision == notice["revision"]
                    ):
                        self.site.run("scontrol", "notify", job, notice["text"])
                        return "slurm"
            except (ValueError, OSError, RuntimeError, subprocess.SubprocessError):
                pass
        folder = self.root / notice["channel"] / job
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = folder / (hashlib.sha256(key.encode()).hexdigest() + ".json")
        if path.exists() and json.loads(path.read_text()) != notice:
            raise ValueError("conflicting notification")
        if not path.exists():
            atomic_json(path, notice)
        return "inbox"
