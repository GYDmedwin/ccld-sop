"""Replay the CM decision boundary for the two training-aware treatments.

The runtime traces are recorded inputs. Only the temporary allocation, node
checks and quote are supplied by the experiment. This does not launch a job,
restore model weights, grant a node, or attest to successful training.
"""

from dataclasses import asdict
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

HERE = Path(__file__).resolve().parent
SOURCES = {
    "exit": "CCLD-Q1/evidence/result/interrupted",
    "degraded": "CCLD-MoveValue/runs/a448/result/node-0/auto1",
    "reroute": "CCLD-RDMA-Balance/evidence/middle/result/node-0/balance3",
}


def _prepare(case, root):
    """Cut before the decision. Never copy plans, later progress or move outcomes."""
    from tools import replay_cm as r
    from tools.replay_benefit import ingest

    src = r.OUTPUT / SOURCES[case]
    if case == "exit":
        r.restore_inputs(src, root)
        meta = r.read(root / "manifest.json")
        files = r.read(src / "checkpoint-files.json")
        for line in (src / "train.log").read_text().splitlines():
            event = r.checkpoint_event(line)
            if event and event["type"] == "checkpoint_saved":
                folder = Path(f"iter_{event['iteration']:07d}")
                if event["path"] == meta["checkpoint"] and any(
                    Path(f).parent == folder and f.endswith(".distcp") and size > 0
                    for f, size in files.items()
                ):
                    r.put(root / "save.json", event["iteration"])
    else:
        meta = r.read(src / "manifest.json")
        domain = r.read(src / "domain.json")
        r.create_inbox(root, meta, domain)
        for f in (src / "events").glob("*.jsonl"):
            start = r.lines(f)[0]
            if start["kind"] != "process_start":
                raise ValueError(f"missing startup evidence in {f.name}")
            r.put(root / "events" / f.name, start)
        # Use the original sequence-to-step conversion and injection filter.
        inbox = SimpleNamespace(root=root)
        ingest(
            SimpleNamespace(ctx=SimpleNamespace(sop_inbox=inbox)),
            src,
            -1,
            89 if case == "degraded" else 96,
        )
        if case == "degraded":
            saved = {
                row["rank"]
                for f in root.glob("worker-*.jsonl")
                for row in r.lines(f)
                if row["event"] == "saved" and row["step"] == 89
            }
            if saved != set(range(domain["world_size"])):
                raise ValueError("incomplete save evidence at the decision boundary")
            r.put(root / "save.json", 89)
            r.put(
                root / "history.json", r.read(src / "sealed.json")["profile"]["history"]
            )
    meta["checkpoint"] = "ckpt" if (root / "save.json").exists() else None
    r.put(root / "manifest.json", meta)


def stage(kit):
    """Add decision inputs and offline helpers to a Q3.1 kit built with dual=True."""
    kit = Path(kit)
    kit.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(__file__, kit / "semantic.py")
    shutil.copyfile(HERE.parents[1] / "tools/replay_cm.py", kit / "role_replay.py")
    shutil.copyfile(HERE.parent / "one_side/boundary.py", kit / "role_boundary.py")
    for case in SOURCES:
        root = kit / "role_inputs" / case
        root.mkdir(parents=True)
        _prepare(case, root)


def _place(r, root, active, spares, health):
    streams = {f: r.lines(f) for f in (root / "events").glob("*.jsonl")}
    starts = sorted((rows[0] for rows in streams.values()), key=lambda x: x["rank"])
    hosts = [row["host"] for row in starts]
    old = list(dict.fromkeys(hosts))
    if active is None:
        active = old
    if isinstance(active, str) or isinstance(spares, str):
        raise ValueError("expected host lists")
    active, spares = list(active), list(spares)
    assigned = active + spares
    if (
        len(active) != len(old)
        or not all(isinstance(h, str) and h.split() == [h] for h in assigned)
        or len(set(assigned)) != len(assigned)
        or hosts != [h for h in old for _ in range(8)]
    ):
        raise ValueError(
            "expected one distinct active host per eight ranks and disjoint spares"
        )
    if health not in ("pass", "fail", "unknown"):
        raise ValueError("health must be pass, fail or unknown")
    mapping = dict(zip(old, active))
    for f, rows in streams.items():
        f.write_text("")
        for row in rows:
            r.append(f, dict(row, host=mapping[row["host"]]))
    return r.Site(
        active,
        assigned,
        assigned if health == "pass" else spares,
        active if health == "fail" else (),
    )


def _price(r, manager, root):
    from adapters.sharing import Sharing
    from ccld_sop.capacity import Quote

    planner = manager.ctx.sop_planner
    repairs = planner.last_health["repairs"]
    (source,) = {planner.view.instances[e["fault_rank"]]["host"] for e in repairs}
    (rail,) = {e["primary"] for e in repairs}
    profile = dict(
        profile=f"rail{rail}",
        bottleneck_host=source,
        history=r.read(root / "history.json"),
    )
    port = Mock(devices_per_host=8)
    # Ask for conditional work at dispatch. This quote confers no ownership.
    port.quote.side_effect = lambda req: Quote(req, None, None)
    client = Sharing(planner, port, "7", profile=profile, budget_ms=30000, dual=True)
    try:
        client.bind_checkpoint(Mock(), Mock())
        r.tick(manager)
        if client.pending:
            client.pending[1].result(timeout=5)
            r.tick(manager)
        if client.move:
            req, source, work, _ = port.move.call_args.args
            return dict(
                optional=req.target - req.minimum, work=asdict(work), source=source
            )
        return {}
    finally:
        client.close()


def decide(case, active=None, spares=(), health="pass", *, expose_files=True):
    """Run the patched controller on a private copy. Spares are already authorized.

    Place the recorded rank blocks on active hosts in rank order. Health is
    the site check result for the original allocation. A positive minimum is
    the unresolved deficit after accounting for local spares.
    """
    if case not in SOURCES:
        raise ValueError(f"unknown replay case {case}")
    staged = (HERE / "role_replay.py").is_file()
    if staged:
        import role_replay as r
        from role_boundary import BoundaryHealth
    else:
        from tools import replay_cm as r
        from experiments.one_side.boundary import BoundaryHealth
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        if staged:
            shutil.copytree(HERE / "role_inputs" / case, root, dirs_exist_ok=True)
        else:
            _prepare(case, root)
        site = _place(r, root, active, spares, health)
        meta = r.read(root / "manifest.json")
        if meta["checkpoint"]:
            meta["checkpoint"] = str(root / "ckpt")
            r.put(root / "manifest.json", meta)
        m = r.manager(root, site)
        if case == "degraded":
            m.ctx.sop_inbox._transport_health = BoundaryHealth()
            m.log_monitor.train_samples = (89 + 448) * 4
        if meta["checkpoint"]:
            # Reconstitute the saved event and file presence only, as in Q2.3.
            step = r.read(root / "save.json")
            folder = root / "ckpt" / f"iter_{step:07d}"
            folder.mkdir(parents=True)
            # Negative control retains the same save message and progress reports.
            if expose_files:
                (folder / "fixture.pt").write_bytes(b"metadata fixture, no weights")
            m.event_bus.publish(
                r.Event(
                    r.EventType.LOG_MONITOR,
                    dict(
                        **m.ctx.sop_inbox.binding,
                        type="checkpoint_saved",
                        iteration=step,
                        path=meta["checkpoint"],
                    ),
                )
            )
        r.tick(m)
        extra = _price(r, m, root) if case == "degraded" else {}
        status = r.read(root / "cm-status.json")
        plan = status["decision"]
        benefit = status.get("benefit") or {}
        return dict(
            action=plan["action"],
            reason=plan["reason"],
            scope=plan["scope"],
            from_step=plan["from_step"],
            minimum=plan["missing_nodes"],
            optional=extra.get("optional", 0),
            target=list(dict.fromkeys(plan["target"])),
            rank_target=plan["target"],
            checkpoint=status["checkpoint_candidate"],
            common_update=status["step_evidence"]["common_update"],
            exits=status["exits"],
            transport=plan.get("transport"),
            training=plan.get("training"),
            work=extra.get("work"),
            source=extra.get("source"),
            saved_s=benefit.get("saved_s"),
            conservative_saved_s=benefit.get("conservative_saved_s"),
        )
