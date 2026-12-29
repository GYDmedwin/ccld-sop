"""Measure the two job paths on the supervisor's own clock, off the data path."""

import json
import os
import threading
import time


class DispatchTrace:
    def __init__(self, stack, planner, mode):
        self.planner = planner
        self.mode = mode
        self.observe_first = os.environ.get("SOP_OBSERVE_FIRST") == "1"
        self.rows = []
        stack.callback(self.save)
        events = planner.inbox.runtime_events
        probe = events.probe

        def instrument(obj, name, phase):
            method = getattr(obj, name)

            def measured(*args):
                if phase == "sample" and probe.cached is not None:
                    return method(*args)
                start = self.start()
                result = method(*args)
                if phase == "attach":
                    if result is not None:
                        self.finish(phase, start, key=args[0], observed_ns=result["observed_ns"])
                elif phase == "sample":
                    self.finish(phase, start, observed_ns=result["observed_ns"])
                elif phase != "record" or probe.sensors.current is not None:
                    self.finish(phase, start)
                return result

            setattr(obj, name, measured)
            stack.callback(setattr, obj, name, method)

        instrument(probe, "sample", "sample")
        instrument(probe.sensors, "record", "record")
        instrument(events, "_attach", "attach")

    @staticmethod
    def start():
        return time.monotonic_ns(), time.thread_time_ns()

    def finish(self, phase, start, **extra):
        end, cpu = self.start()
        self.rows.append(
            dict(
                phase=phase,
                begin=start[0],
                end=end,
                thread=threading.get_ident(),
                cpu=cpu - start[1],
                **extra
            )
        )
        return end, cpu

    def tick(self, start):
        steps = self.planner.view.steps
        self.finish(
            "tick",
            start,
            common=(steps.updated if steps else 0) or 0,
            valid=bool((self.planner.last_coverage or {}).get("valid")),
        )

    def save(self):
        with (self.planner.root / "dispatch.jsonl").open("x") as out:
            for row in self.rows:
                print(json.dumps(row, separators=(",", ":")), file=out)
