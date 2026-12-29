"""Operator requests and targeted site checks. No changes to job authority."""

from dataclasses import asdict
import json
import re

from ccld_sop.impact import AssistanceUpdate


def read_assistance(site, scope):
    """Read one controller-owned token, using the *native* job identity.

    A missing token means no recorded request. An unverified job binding or a
    missing job record is never interpreted as a successful resolution.
    """
    job, attempt, epoch = scope
    if not re.fullmatch("[0-9]+", job):
        raise ValueError("invalid job")
    job_info = site.fields(site.run("scontrol", "-o", "show", "job", job))
    if (job_info.get("JobId"), job_info.get("JobState"), job_info.get("Restarts")) != (
        job,
        "RUNNING",
        "0",
    ):
        raise ValueError("recheck job registration")
    token = job_info.get("SystemComment", "").split(" ", 1)[0]
    if token in ("", "-", "(null)") or token.startswith("SOP3:IMPACT:"):
        return None
    if not token.startswith("SOP3:HELP:"):
        raise ValueError("unavailable operator record")
    return parse_help(job, token, scope)


def parse_help(job, token, scope=None):
    run, generation, revision, stamp, ticket, state, reason, common, request, *extra = (
        token[10:].split("/")
    )
    if scope is not None and (job, run, int(generation)) != scope:
        raise ValueError("recheck job generation")
    if extra not in ([], ["advanced"], ["interrupted"]) or state not in (
        "open",
        "withdrawn",
    ):
        raise ValueError("recheck job generation")
    return AssistanceUpdate(
        job,
        run,
        int(generation),
        int(revision),
        int(stamp),
        ticket,
        state,
        reason,
        None if common == "-" else int(common),
        None if request == "-" else request,
        extra[0] if extra else "unconfirmed",
    )


class SiteReview:
    """One maintenance check, one current version, one host per targeted job.

    Registration and allocation come from the site. A job answer describes
    its use of a host. It can neither release that host nor satisfy an NHC.
    """

    def __init__(self, case):
        self.case = case
        self.revision = 0
        self.targets = {}

    def revise(self, revision, targets):
        from cluster_manager.runtime.sop import atomic_json
        from adapters.inspection import Question

        if type(revision) is not int or revision <= 0 or not self.case:
            raise ValueError("missing maintenance reference")
        if revision < self.revision or (
            revision == self.revision and targets != self.targets
        ):
            raise ValueError("stale or conflicting maintenance version")
        if len({directory for directory, _ in targets.values()}) != len(targets) or any(
            not host for _, host in targets.values()
        ):
            raise ValueError("use a private scope and a single host per job")
        # Validate the entire issue before publishing any change of scope.
        outgoing = [
            (
                directory,
                Question(
                    self.case, revision, *scope, host if scope in targets else None
                ),
            )
            for scope, (directory, host) in {**self.targets, **targets}.items()
        ]
        for directory, q in outgoing:
            atomic_json(directory / "question.json", asdict(q))
        self.revision, self.targets = revision, dict(targets)

    def status(self, scope, lookup):
        """lookup(native job ID) returns its trusted (binding, current hosts)."""
        from adapters.inspection import Question

        directory, host = self.targets[scope]
        pending = dict(allocation="unknown", use="unknown", progress="unconfirmed")
        try:
            bound, members = lookup(scope[0])
            if (
                bound != scope
                or not isinstance(members, (list, set, tuple, frozenset))
                or not members
                or not all(isinstance(h, str) and h for h in members)
            ):
                return pending
            if host not in members:
                return dict(pending, allocation="outside_job")
            pending["allocation"] = "held"
            current = Question(**json.loads((directory / "question.json").read_text()))
            if current != Question(self.case, self.revision, *scope, host):
                return pending
            answer = json.loads((directory / "answer.json").read_text())
            if not isinstance(answer, dict):
                return pending
            q = Question(**answer.pop("question"))
            if q != current:
                return pending
            step = answer.get("common")
            if (
                (step is not None and (type(step) is not int or step < 0))
                or (
                    "degraded" in answer
                    and (
                        answer["degraded"] is not True
                        or answer.get("progress") != "advanced"
                    )
                )
                or answer.get("use")
                not in ("training", "standby", "transition", "unknown")
                or answer.get("progress")
                not in ("advanced", "interrupted", "unconfirmed")
                or (answer.get("progress") == "advanced" and not answer.get("common"))
            ):
                return pending
            return dict(
                pending,
                **{
                    k: answer[k]
                    for k in ("use", "progress", "common", "degraded")
                    if k in answer
                }
            )
        except (ValueError, KeyError, RuntimeError, TypeError, OSError):
            return pending
