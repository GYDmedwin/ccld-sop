"""Follow live evidence while the initial workers keep training."""

import json
import os
import time
from pathlib import Path

from boundary import BoundaryHealth
from live import tick
from cluster_manager.runtime.sop import atomic_json


class Checkpoints(BoundaryHealth):
    """Use the worker telemetry reader and its per-stream offsets exactly once."""

    def __init__(self):
        super().__init__()
        self.saved = {}

    def add(self, kind, row):
        super().add(kind, row)
        if kind == "worker" and row.get("event") == "saved":
            step, r = row["step"], row["rank"]
            group = self.saved.setdefault(step, {})
            assert r not in group and 0 <= r < 16
            assert self.layouts[r]["pid"] == row["worker_pid"]
            group[r] = (row["model"], row["adamw"])

    def publish(self, m, announce, trace):
        p = m.ctx.sop_planner
        for step, digests in sorted(self.saved.items()):
            if (
                step > (p.updated or 0)
                or step in p.view.saved_steps
                or len(digests) < 16
            ):
                continue
            assert all(digests[r] == digests[r + 8] for r in range(8))
            directory = p.view.checkpoint / f"iter_{step:07d}"
            if not all(
                (directory / f"{r}.pt").is_file()
                and (directory / f"{r}.pt").stat().st_size > 0
                for r in range(8)
            ):
                continue
            announce(m, "checkpoint_saved", step)
            trace("checkpoint", step=step, common=p.updated)


def begin(m, announce, trace):
    p = m.ctx.sop_planner
    observer = Checkpoints()
    p.inbox._transport_health = observer
    from adapters.reroute import listen
    with listen(p) as wait:
        return _await_observation(m, announce, trace, observer, wait)


def _await_observation(m, announce, trace, observer, wait):
    p = m.ctx.sop_planner
    deadline = time.monotonic() + 175
    while time.monotonic() < deadline:
        observer.publish(m, announce, trace)
        tick(m)
        h = p.last_health or {}
        if (
            p.view.candidate()
            and h.get("performance") == "observed"
            and h["transport"] == "frames_repaired"
            and p.last_coverage["valid"]
        ):
            atomic_json(p.root / "observed.json", h)
            trace(
                "ccld",
                report=dict(
                    step=h["common"],
                    communication=h["communication"],
                    connections=[r["connection"] for r in h["repairs"]],
                ),
            )
            return h
        wait(0.06)
    raise TimeoutError("no complete training evidence")


def follow(m, session, *, announce, inspect, trace, ticket, total):
    """The experiment controls only inspection and message latency, never policy."""
    p = m.ctx.sop_planner
    log = p.root / "decisions.jsonl"
    observer = p.inbox._transport_health
    deadline = time.monotonic() + 225
    last = None
    with log.open("x", buffering=1) as file:
        while time.monotonic() < deadline:
            if ticket is not None and session.port.ready_due():
                inspect(ticket)
                ticket = None
            observer.publish(m, announce, trace)
            before = session.move
            plan, _ = tick(m)
            benefit = p.last_benefit or {}
            if session.hold:
                raise RuntimeError(session.hold)
            req = session.move or before
            common = p.updated
            item = dict(
                common=common,
                checkpoint=p.view.candidate(),
                mono=time.monotonic_ns(),
                benefit=benefit,
                action=plan["action"],
                reason=plan["reason"],
                request=req.request_id if req else None,
                stage=session.stage,
                receiving=session.receiving is not None,
                coverage=p.last_coverage,
                training=(p.last_health or {}).get("training"),
            )
            print(json.dumps(item, allow_nan=False), file=file)
            key = (
                plan["action"],
                session.stage,
                session.receiving is not None,
                benefit.get("verdict"),
                item["checkpoint"],
            )
            if last != key:
                trace(
                    "planning",
                    common=common,
                    state=key,
                    request=item["request"],
                    benefit=benefit,
                )
                last = key
            if session.approval:
                assert session.proof and plan["action"] == "REPLACE"
                return plan
            if session.port.returned:
                inspect(None)
                session.port.returned = False
            if common == total and not (
                session.move or session.grant or session.receiving
            ):
                if ticket is not None:
                    inspect(ticket)
                return None
            if p.view.exits and common != total:
                raise RuntimeError("initial workers exited early")
            time.sleep(0.12)
    raise TimeoutError("initial group did not finish or hand over")
