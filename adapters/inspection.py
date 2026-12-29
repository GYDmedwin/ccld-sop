"""A site question is read-only. It cannot publish a plan or approve a release.

The optional pilot uses a private per-execution directory and atomic snapshots.
Each side writes only its own file. No subscription is needed for ordinary jobs.
"""

from dataclasses import asdict, dataclass
import json
import logging

from cluster_manager.runtime.sop import atomic_json
from ccld_sop.policy import Action

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Question:
    case: str
    revision: int
    job_id: str
    attempt: str
    epoch: int
    host: str | None  # None retires the earlier question for this job.

    def __post_init__(self):
        if (
            type(self.revision) is not int
            or self.revision < 1
            or type(self.epoch) is not int
            or self.epoch < 0
            or not all(
                isinstance(x, str) and x.strip()
                for x in (self.case, self.job_id, self.attempt)
            )
            or (
                self.host is not None
                and (not isinstance(self.host, str) or not self.host.strip())
            )
        ):
            raise ValueError("invalid maintenance question")

    @property
    def scope(self):
        return self.job_id, self.attempt, self.epoch


class JobCheck:
    """Answer once for use, then only if fresh training progress becomes known."""

    def __init__(self, directory):
        self.directory = directory
        self.current = self.last = self.before = None

    def observe(self, session, facts, plan, review):
        try:
            self._answer(session, facts, plan, review)
        except FileNotFoundError:
            return
        except (ValueError, KeyError, TypeError, RuntimeError, OSError):
            # An unavailable review channel cannot interrupt training.
            log.warning("Cannot verify site question", exc_info=True)

    def _answer(self, s, facts, plan, review):
        q = Question(**json.loads((self.directory / "question.json").read_text()))
        p = s.planner
        if (
            q.scope != (s.job_id, p.view.attempt, p.view.epoch)
            or q.scope != s.port.scope
        ):
            return
        if q != self.current:
            if (
                self.current
                and q.case == self.current.case
                and q.revision <= self.current.revision
            ):
                return
            if q.host and q.case.startswith("device-"):
                # A historical finding is a site restriction on reuse. It is
                # not evidence that this Job lost a worker or a whole node.
                ticket = q.case[7:]
                targets = s.port.restriction(q.host, ticket)
                if not targets:
                    return
                if q.host not in p.reviews or p.reviews[q.host]["status"] == "NORMAL":
                    p.reviews[q.host] = dict(
                        ticket=ticket, component=True, status="inspect_on_return",
                        targets=targets, finding=targets[0],
                    )
                p.refresh = p.dirty = True
            self.current, self.before, self.last = q, facts.common_update, None
        if not q.host or (self.last and self.last["progress"] != "unconfirmed"):
            return
        # A transfer or an unconfirmed stop cannot attest to an idle standby.
        if (
            s.hold
            or s.activated
            or s.need
            or getattr(s, "move", None)
            or getattr(getattr(s, "owner", None), "frozen", False)
            or plan.action not in (Action.CONTINUE, Action.WAIT)
        ):
            use = "transition"
        elif facts.conflict or not all(facts.hosts):
            use = "unknown"
        elif q.host in facts.hosts:
            use = "training"
        else:
            pool = p.manager.ctx.node_pool_proxy
            with pool.pool_lock:
                use = "standby" if q.host in pool.backup_nodes() else "unknown"
        step = facts.common_update
        progress = "unconfirmed"
        if not facts.conflict:
            if facts.interrupted:
                progress = "interrupted"
            elif step and step > (self.before or 0) and not facts.awaiting_progress:
                progress = "advanced"
        answer = dict(
            question=asdict(q),
            use=use,
            progress=progress,
            common=None if facts.conflict else step,
        )
        if progress == "advanced" and (review or {}).get("state") == "degraded":
            answer["degraded"] = True
        if self.last and (use, progress) == (self.last["use"], self.last["progress"]):
            return
        atomic_json(self.directory / "answer.json", answer)
        self.last = answer
