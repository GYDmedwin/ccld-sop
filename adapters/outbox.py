"""Ordered advisory records on an existing execution binding."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import logging
import time

from cluster_manager.config.global_config import INTERVAL_MONITOR
from cluster_manager.runtime.sop import atomic_json

log = logging.getLogger(__name__)


class JobOutbox:
    """One ordered stream per existing job / attempt / membership directory."""

    def __init__(self, inbox, job_id=None):
        self.job = inbox.job
        self.job_id = str(job_id) if job_id is not None else None
        self.binding = dict(inbox.binding)
        self.path = inbox.root / f"{self.name}.jsonl"
        self.cursor = inbox.root / f"{self.name}-sent.json"
        self.pending = deque()
        self.port = self.pool = self.future = self.last = None
        self.retry_at = 0
        self.disabled = False
        self.volatile = False
        try:
            sent = json.loads(self.cursor.read_text()) if self.cursor.exists() else 0
            if self.path.exists():
                with self.path.open() as stream:
                    for line in stream:
                        row = self.record_type(**json.loads(line))
                        if (
                            row.job != self.job
                            or row.revision != self.revision + 1
                            or any(
                                getattr(row, k) != v for k, v in self.binding.items()
                            )
                        ):
                            raise ValueError("inconsistent job history")
                        self.last = row
                        if row.revision > sent:
                            self.pending.append(row)
            if not 0 <= sent <= self.revision:
                raise ValueError("invalid job cursor")
        except (ValueError, TypeError, OSError):
            self.disabled = True
            log.exception(
                "Cannot reconcile job reports. Training decisions are unaffected"
            )

    @property
    def revision(self):
        return self.last.revision if self.last else 0

    def connect(self, port):
        """Can bind without a capacity session. Never read or claim its mailbox."""
        if (
            self.port is not None
            or (self.job_id is not None and self.job_id != port.scope[0])
            or port.scope[1:] != (self.binding["attempt"], self.binding["epoch"])
        ):
            raise ValueError("duplicate or foreign job report port")
        self.port = port
        self.job_id = port.scope[0]
        self.retry_at = 0
        self.poll()

    def _deliver(self):
        while self.pending:
            row = self.pending[0]
            try:
                self.send(row)
                if not self.volatile:
                    atomic_json(self.cursor, row.revision)
            except Exception:
                log.exception("%s update %s remains pending", self.name, row.revision)
                self.retry_at = time.monotonic() + max(1, float(INTERVAL_MONITOR))
                return
            self.pending.popleft()

    def poll(self):
        if (
            self.disabled
            or not self.pending
            or not self.port
            or self.future
            and not self.future.done()
            or time.monotonic() < self.retry_at
        ):
            return
        # A blocked notification must not delay a quote, a check or a restart.
        if not self.pool:
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=self.name)
        self.future = self.pool.submit(self._deliver)

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True)
            self.pool = self.future = None
            # A final append can race with the worker's last empty check.
            if self.pending and time.monotonic() >= self.retry_at:
                self._deliver()
        self.port = None

    def _publish(self, **fields):
        if self.disabled:
            return
        row = self.record_type(
            job=self.job,
            **self.binding,
            revision=self.revision + 1,
            observed_ns=time.time_ns(),
            **fields,
        )
        if not self.volatile:
            try:
                with self.path.open("a") as output:
                    output.write(json.dumps(asdict(row)) + "\n")
            except OSError:
                # Do not persist a cursor or a later row beyond a missing one.
                self.volatile = True
                log.exception("Cannot persist job update. Keeping reports in memory")
        self.last = row
        self.pending.append(row)
        self.poll()
