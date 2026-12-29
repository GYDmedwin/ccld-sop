"""One supervised Job writer per execution directory. The site never runs a plan."""

from contextlib import contextmanager
import fcntl
import json
import secrets
import subprocess
import time

from cluster_manager.runtime.sop import atomic_json


LINK_ERRORS = (
    OSError,
    ValueError,
    KeyError,
    TypeError,
    RuntimeError,
    subprocess.SubprocessError,
)


def read(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


@contextmanager
def exclusive(root):
    """The complete writer lifetime, including callbacks, must fit inside this lock."""
    with (root / "manager.lock").open("a") as fd:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def exited(view):
    return sorted(
        [rank, item["instance"], item["pid"]] for rank, item in view.exits.items()
    )


def members(scope, lookup):
    bound, hosts = lookup(scope[0])
    if tuple(bound) != tuple(scope) or not hosts or len(set(hosts)) != len(hosts):
        raise ValueError("stale site registration")
    return sorted(hosts)


class AwaitHandback(RuntimeError):
    """Retry registration after the site has reconciled any transfers."""


class JobLink:
    """Opt in on a trusted per-execution path, before opening any execution owner."""

    def __init__(self, planner, job, lookup, *, interval):
        self.planner, self.lookup = planner, lookup
        self.root = planner.root
        self.scope = [str(job), planner.view.attempt, planner.view.epoch]
        self.boot = secrets.token_hex(12)
        self.interval = interval
        self.next = 0
        self.active = False
        self.closed = True
        self.lease = exclusive(self.root)
        self.path = self.root / "job-link.json"
        self.offer = self.root / "duty.json"
        self.accepted = None

    def __enter__(self):
        if not self.lease.__enter__():
            self.lease.__exit__(None, None, None)
            raise RuntimeError("execution already supervised")
        # Only the first writer on a new registration may start without a handback.
        self.active = not self.path.exists() and not self.offer.exists()
        try:
            if not self.active:
                prior, ticket = read(self.path), read(self.offer)
                if not (
                    prior
                    and prior["scope"] == self.scope
                    and ticket
                    and ticket["scope"] == self.scope
                    and ticket["owner"] == "site"
                    and ticket["ready"]
                ):
                    raise AwaitHandback("awaiting site reconciliation")
        except BaseException:
            self.lease.__exit__(None, None, None)
            raise
        self.closed = False
        self.planner.job_link = self
        self.sync()
        return self

    def __exit__(self, *exc):
        self.active = False
        self.closed = True
        self.lease.__exit__(*exc)

    def sync(self):
        """Called by the planning loop. A heartbeat alone never lifts a hold."""
        if self.closed:
            return False
        if time.monotonic() < self.next:
            return self.active
        self.next = time.monotonic() + self.interval
        p = self.planner
        view = p.view
        steps = view.steps
        current = (
            steps.updated
            if steps
            and not steps.issue
            and steps.samples
            and steps.common == steps.updated
            else None
        )
        try:
            ticket = read(self.offer)
            if ticket is None and (self.accepted or self.offer.exists()):
                self.active = False
                return False
            if ticket is not None:
                self.active = False
                if ticket["scope"] != self.scope:
                    return False
                if (
                    self.accepted
                    and ticket["owner"] == self.boot
                    and ticket["token"] == self.accepted
                ):
                    self.active = True
                elif ticket["owner"] == "site":
                    self.accepted = None
                    if ticket["ready"] and ticket["candidate"] == self.boot:
                        self._accept(ticket, current)
            atomic_json(
                self.path,
                dict(
                    scope=self.scope,
                    boot=self.boot,
                    observed_ns=time.time_ns(),
                    common=current,
                    accepted=self.accepted,
                    active=self.active,
                ),
            )
        except LINK_ERRORS:
            self.active = False
        return self.active

    def _accept(self, ticket, current):
        view = self.planner.view
        hosts = members(self.scope, self.lookup)
        if (
            hosts == ticket["hosts"]
            and not view.unavailable
            and exited(view) == ticket["exits"]
            and not self.planner.inbox.failed_streams
            and len(view.instances) == view.world
            and {i["host"] for i in view.instances.values()} <= set(hosts)
            and (current or ticket["exits"])
            and (current or 0) >= ticket["floor"]
            and not (self.root / "hold.json").exists()
        ):
            self.accepted = ticket["token"]
            self.duties = ticket["pending"]
