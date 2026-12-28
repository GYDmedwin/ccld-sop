"""Step-writer coverage. No device calls, collectives or extra per-step I/O."""

import json
from threading import Thread
import time


class StepReporter:
    """A heartbeat independent of the training loop, scoped to one supervised writer."""

    def __init__(self, path, identity, interval):
        self.path = path.parent.parent / "observations" / path.name
        self.identity = dict(identity, source="steps")
        self.interval = interval
        self.latest = None
        self.failed = False

    def send(self):
        # Snapshot the producer watermark, not the tail currently visible at CM.
        stamp = time.time_ns()
        row = dict(
            self.identity,
            observed_ns=stamp,
            iteration=self.latest,
            kind="input_gap" if self.failed else "step_observation",
        )
        try:
            self.path.parent.mkdir(exist_ok=True)
            with self.path.open("a") as stream:
                stream.write(json.dumps(row) + "\n")
        except OSError:
            # If this stream is unavailable too, its old evidence expires at CM.
            pass

    def start(self):
        def beat():
            while True:
                time.sleep(self.interval)
                if self.failed:
                    return
                self.send()

        Thread(target=beat, daemon=True, name="sop-step-observer").start()

    def fail(self):
        self.failed = True
        self.send()


class Coverage:
    """Only a fresh end-to-end observation can turn missing progress into a stall."""

    def __init__(self):
        self.reports = {}

    def observe(self, view, row):
        r = row.get("rank")
        if type(r) is not int:
            return
        proc = view.instances.get(r)
        if (
            not proc
            or row.get("instance") != proc["instance"]
            or row.get("pid") != proc["pid"]
            or type(row.get("pid")) is not int
            or row.get("attempt") != view.attempt
            or type(row.get("epoch")) is not int
            or row["epoch"] != view.epoch
        ):
            return
        stamp = row.get("observed_ns")
        if type(stamp) is not int or stamp <= 0 or stamp > time.time_ns():
            return
        prev = self.reports.get(r)
        if prev and stamp <= prev["observed_ns"]:
            return
        self.reports[r] = row

    def status(self, view, *, since_ns, max_age_s):
        now = time.time_ns()
        cutoff = max(since_ns, now - int(max_age_s * 1e9))
        missing, failed, behind = [], [], []
        for r in range(view.world):
            report = self.reports.get(r)
            step = view.steps.latest.get(r) if view.steps else None
            # Aging out a failure cannot turn it into proof of a healthy writer.
            if report and report["kind"] == "input_gap":
                failed.append(r)
            elif not report or not cutoff <= report["observed_ns"] <= now:
                missing.append(r)
            elif (
                not step
                or type(report.get("iteration")) is not int
                or report["iteration"] > step[0]
                or (since_ns and step[0] != report["iteration"])
            ):
                behind.append(r)
        log_ahead = (view.iteration or 0) > (
            (view.steps.common if view.steps else 0) or 0
        )
        return dict(
            valid=not (missing or failed or behind or log_ahead),
            reported_ranks=len(self.reports),
            oldest_observed_ns=min(
                (x["observed_ns"] for x in self.reports.values()), default=None
            ),
            missing_or_stale=missing,
            writer_failed=failed,
            watermark_mismatch=behind,
            log_ahead=log_ahead,
        )


class TrainingReview:
    """Check throughput after a slow signal even if no transport replay occurred.

    Only opt in for a fixed-work profile. Two consecutive windows use the same
    settings as the transport observer. This report never authorizes a move.
    """

    def __init__(self, observer, reference_ms):
        from collections import deque
        from math import isfinite

        if reference_ms is not None and (
            type(reference_ms) not in (int, float)
            or not isfinite(reference_ms)
            or reference_ms <= 0
        ):
            raise ValueError("invalid step-time reference")
        self.reference = reference_ms
        self.window, self.threshold = observer.window, observer.threshold
        self.rows = deque(maxlen=2 * self.window + 1)
        self.signal = None
        self.since = None

    def observe(self, row):
        from math import isfinite

        step, elapsed, samples = (
            row.get(k) for k in ("cur_iter", "iter_time_ms", "consumed_samples")
        )
        if type(step) is not int or self.rows and step <= self.rows[-1][0]:
            return
        if (
            row.get("skipped_iterations") != 0
            or type(samples) is not int
            or type(elapsed) not in (int, float)
            or not isfinite(elapsed)
            or elapsed <= 0
            or row.get("is_ckpt")
        ):
            self.rows.clear()
            return
        if self.rows and self.rows[-1][0] + 1 != step:
            self.rows.clear()
        self.rows.append((step, samples, elapsed))

    def check(self, view, health):
        signal = (view.last_slow, next(reversed(view.skews.values()), None))
        steps = view.steps
        current = steps.updated if steps else None
        if signal == (None, None) and not self.reference:
            return
        if signal != self.signal:
            self.since = (current or 0) if any(signal) else 0
            self.signal = signal
        if (
            health.get("performance") == "observed"
            and health.get("training")
            and len(health.get("windows", ())) >= 2
            and health["windows"][-2]["first"] > self.since
        ):
            return dict(state=health["training"], source="transport_windows")
        if (
            not self.reference
            or len(self.rows) < self.rows.maxlen
            or not steps
            or steps.issue
            or steps.updated != steps.common
            or self.rows[-1][:2] != (current, steps.samples)
            or self.rows[0][0] < self.since
        ):
            if any(signal):
                return dict(state="insufficient", source="training_log")
            return
        points = list(self.rows)
        increments = {b[1] - a[1] for a, b in zip(points, points[1:])}
        if len(increments) != 1 or min(increments) <= 0:
            return dict(state="insufficient", source="training_log")
        losses = [
            1
            - self.reference
            * self.window
            / sum(x[2] for x in points[i : i + self.window])
            for i in (1, self.window + 1)
        ]
        state = (
            "degraded"
            if min(losses) >= self.threshold
            else ("stable" if max(losses) < self.threshold else "inconclusive")
        )
        return dict(
            state=state, source="training_log", first=points[1][0], last=current,
            losses=losses,
        )
