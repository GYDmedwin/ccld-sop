"""Read the real job inbox in plan-only mode. No node action or job submission."""

from dataclasses import asdict
import json
import logging
import socket
import time

from tools.replay_cm import Site, manager, tick
from cluster_manager.runtime.sop_cli import read_training
from adapters.hardware import device_for


def measure(root, probe, stack):
    """Measure only the test process's calling thread, excluding the trace write."""
    stream = stack.enter_context((root / "device-cost.jsonl").open("x", buffering=1))
    sensors = probe.sensors
    print(
        json.dumps(
            dict(
                phase="start",
                time_ns=time.time_ns(),
                interval_s=sensors.interval,
                channels=len(sensors.channels),
            )
        ),
        file=stream,
    )

    def wrap(method, phase):
        def measured():
            if phase == "analysis" and probe.cached is not None:
                return method()
            start, cpu = time.perf_counter_ns(), time.thread_time_ns()
            result = method()
            cpu = time.thread_time_ns() - cpu
            elapsed = time.perf_counter_ns() - start
            if phase == "analysis" or sensors.current is not None:
                print(
                    json.dumps(
                        dict(
                            phase=phase,
                            time_ns=time.time_ns(),
                            cpu_ns=cpu,
                            elapsed_ns=elapsed,
                            fresh=sensors.current is not None,
                            retained=len(sensors.frames),
                        )
                    ),
                    file=stream,
                )
            return result

        return measured

    sensors.record = wrap(sensors.record, "record")
    probe.sample = wrap(probe.sample, "analysis")
    stack.callback(
        lambda: print(json.dumps(dict(phase="end", time_ns=time.time_ns())), file=stream)
    )


def attach(root, stack):
    # Use the same job loop as in the existing controller replays. The training
    # and evidence sources are live. The resource boundary supplies no PASS.
    logging.getLogger("cluster_manager.config.global_config").setLevel(logging.WARNING)
    here = socket.gethostname()
    job = manager(root, Site([here], [here]))
    inbox = job.ctx.sop_inbox
    probe = inbox.runtime_events.probe
    measure(root, probe, stack)
    sources = {
        str(p.relative_to(probe.root)): dict(
            value=value, device=device_for(probe.root, p, probe.paths[p])
        )
        for p, value in probe.baseline.items()
    }
    (root / "sensors.json").write_text(json.dumps(sources))
    stream = stack.enter_context((root / "batches.jsonl").open("x", buffering=1))
    seen = {}

    def observe():
        read_training(inbox, job.event_bus)
        plan, _ = tick(job)
        delta = {
            str(p.relative_to(root)): pos
            for p, pos in inbox.offsets.items()
            if pos != seen.get(p, 0)
        }
        seen.update(inbox.offsets)
        updates = job.ctx.sop_planner.runtime_updates
        if delta or updates:
            view = inbox.view.status()
            # The byte offsets and the plan are test evidence, never event fields.
            print(
                json.dumps(
                    dict(
                        time_ns=time.time_ns(),
                        offsets=delta,
                        events=[asdict(e) for e in updates],
                        decision=[plan["action"], plan["reason"]],
                        assessment=view["assessment"],
                        common_update=view["step_evidence"]["common_update"],
                        coverage=(probe.cached or {}).get("coverage"),
                        # Test-only, one record per sampled batch, never on the Job wire.
                        checked=(
                            {
                                device: sorted(channels)
                                for device, channels in probe.sensors.checked.items()
                            }
                            if probe.cached
                            else None
                        ),
                    ),
                    separators=(",", ":"),
                ),
                file=stream,
            )

    return inbox, observe
