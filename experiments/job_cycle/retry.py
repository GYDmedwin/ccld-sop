"""Private CPU/TCP cluster. Inject evidence and worker exits, never a Job decision."""

import argparse
from contextlib import closing
import json
import logging
from pathlib import Path
import secrets
import subprocess
import sys

from tools import replay_cm as r
from adapters.coordination import Coordination
from adapters.metastack.incidents import IncidentDesk, SiteInbox
from experiments.job_cycle.controller import controller
from experiments.job_cycle.local import checkpoint
from experiments.q32.local_execution import staged_workers

# Endpoints are effective updates before the injected exits. A second exit
# kills the opposite rank. These numbers are not visible to the planner.
FAILURES = {
    "clean": (),
    "pause": (),
    "once": (30,),
    "before_first": (30,),
    "replay": (30, 27),
    "repeat": (30, 30),
    "advanced": (30, 36),
    "conflict": (30,),
    "signature": (30,),
    "tentative": (30,),
}
TOTAL = 48


def evidence(case):
    if case == "signature":
        from ccld.analyzer.ccld_analyze import admission_mismatch

        states = {
            r: dict(event="entered", op="AllReduce", count=64 + r, datatype="float32")
            for r in (0, 1)
        }
        # Synthetic metadata through the analyzer. The TCP payload is untouched.
        return dict(
            admission_mismatch("bade123456781234", 31, states, 2),
            rank_mapping_status="verified", comm_members=[0, 1], parallel_domain="DP",
            domain_source="communicator_map", global_roots=[],
        )
    if case in ("conflict", "tentative"):
        return dict(kind="requirement_conflict", expected="v1", observed="v2",
                    verified=case == "conflict")


def interrupt(pair, job, procs, at, case):
    p = job.ctx.sop_planner
    root, epoch = p.root, p.view.epoch
    assert pair.wait(root, procs, "paused") == [at, at]
    r.tick(job)
    if epoch == 0:
        checkpoint(job, "saved", r.read(root / "saved.json"))
        row = evidence(case)
        if row:
            r.append(root / "watch/watch.jsonl", dict(p.inbox.binding, **row))
    stop_group(root, procs, 1 - epoch % 2, "resume.json")
    assert p.updated == at


def stop_group(root, procs, rank, release):
    victim = procs[rank]
    victim.terminate()
    assert victim.wait(10) != 0
    r.put(root / release, {})
    for rank, child in enumerate(procs):
        assert child.wait(15) != 0
        path = root / f"events/{rank}.jsonl"
        start = r.lines(path)[0]
        assert start["pid"] == child.pid
        r.append(path, dict(start, kind="process_exit", code=child.returncode))


def run(folder, case):
    folder.mkdir(parents=True)
    attempt = secrets.token_hex(12)
    hosts = ["v0001", "v0002"]
    site = r.Site(hosts, hosts, hosts + ["v0003"])
    init = dict(job="1", attempt=attempt, epoch=0, hosts=hosts, delay_ms=0)
    meta = dict(job="1", attempt=attempt, epoch=0, step_receipts=True,
                checkpoint=str(folder / "checkpoints"))
    domain = dict(world_size=2, groups=[
        dict(axis="DP", comm_hash="bade123456781234", ranks=[0, 1])
    ])
    stops = FAILURES[case]
    children, decisions, launches = [], [], []
    pause = None
    final = None
    with staged_workers(folder), controller(folder, site, init) as (api, port):
        import pair

        def spawn(action):
            epoch = action["epoch"]
            root = folder if not epoch else folder / f"epoch-{epoch}"
            if epoch:
                root.mkdir()
            spec = dict(meta, epoch=epoch)
            if epoch:
                spec["resume_step"] = action["checkpoint"]
                spec["restart"] = action["restart"]
            r.create_inbox(root, spec, domain)
            at = stops[epoch] if epoch < len(stops) else None
            r.put(root / "allocation.json", dict(
                action, updates=TOTAL, pause_after=30 if case == "pause" else at,
            ))
            workers = pair.spawn(root)
            children.extend(workers)
            pair.wait(root, workers, "ready")
            mgr = r.manager(root, site)
            r.tick(mgr)
            if not epoch or case != "before_first":
                r.put(root / "window.json", {})
            return mgr, workers

        def retire(action):
            assert all(child.poll() is not None for child in procs)
            ids = [r.lines(p.root / f"events/{rnk}.jsonl")[0]["instance"] for rnk in (0, 1)]
            assert ids == action["old_instances"]
            return ids

        def launch(action):
            nonlocal successor
            launches.append(action["epoch"])
            fresh, workers = successor = spawn(action)
            nxt = fresh.ctx.sop_inbox
            if case == "before_first":
                # Workers reached ready after loading. Both exit before any update.
                stop_group(nxt.root, workers, 0, "window.json")
                checkpoint(fresh, "loaded", action["checkpoint"])
                r.tick(fresh)
                successor = None
                return action["request"], nxt, None
            proof = pair.wait(nxt.root, workers, "proof")
            for rank, item in enumerate(proof):
                assert item["request"] == action["request"] and item["pid"] == workers[rank].pid
                saved = next(x for x in r.lines(folder / f"worker-{rank}.jsonl")
                             if x.get("step") == action["checkpoint"])
                loaded = r.lines(nxt.root / f"worker-{rank}.jsonl")[0]
                assert loaded["event"] == "restored" and loaded["state"] == saved["state"]
            checkpoint(fresh, "loaded", action["checkpoint"])
            r.tick(fresh)
            return proof[0]["request"], nxt, {x["rank"]: x["state"] for x in proof}

        try:
            job, procs = spawn(init)
            while True:
                p = job.ctx.sop_planner
                epoch = p.view.epoch
                successor = None
                with closing(Coordination(p, port, "1", budget_ms=60000)) as session:
                    session.bind_checkpoint(retire, launch)
                    session.enable_execution()
                    if epoch < len(stops):
                        interrupt(pair, job, procs, stops[epoch], case)
                    else:
                        if case == "pause":
                            assert pair.wait(p.root, procs, "paused") == [30, 30]
                            r.tick(job)
                            job.event_bus.publish(r.Event(
                                r.EventType.LOG_MONITOR,
                                dict(p.inbox.binding, type="hang", cur_iter=30),
                            ))
                            pause = r.tick(job)[0]["action"]
                            assert pause == "WAIT" and not p.assistance.last
                            r.put(p.root / "resume.json", {})
                        final = pair.joined(p.root, procs)[0]
                    plan, _ = r.tick(job)
                    # A second evaluation of identical evidence must not act again.
                    assert r.tick(job) == (plan, "NONE")
                    decisions.append(dict(
                        epoch=epoch, common=p.updated, action=plan["action"], reason=plan["reason"],
                        high_water=p.inbox.retry_through, loaded=p.view.loaded,
                        first=p.view.steps.first_after_load,
                    ))
                assert not p.reports.pending and not p.assistance.pending
                if successor is None:
                    break
                job, procs = successor
                port = api.port_for(attempt, epoch + 1, hosts)
            # Replay the desk's persistent cursor and delivery receipts, too.
            for _ in range(2):
                desk = IncidentDesk(folder / "desk")
                desk.poll(folder / "ctld.log")
                desk.deliver(SiteInbox(api, folder / "inbox"))
            notices = list(desk.deliveries.values())
            log = folder / "user-inbox.jsonl"
            received = r.lines(log) if log.exists() else []
            native = api.exchange("read")
            assert native["allocation"] == hosts and native["mailbox"] == "-"
            assert not desk.devices and not site.banned
            assert all(x["command"].startswith(("SOP3:IMPACT:", "SOP3:HELP:"))
                       for x in api.events)
            assert not any(n["channel"] == "operator" for n in notices)
            summary = dict(
                case=case, pause=pause, decisions=decisions, notices=[n["kind"] for n in notices],
                intervention=received, restarts=len(launches), resumed=native["notifications"],
                hold=session.hold and session.hold["reason"],
                allocation=native["allocation"], final=final and final["step"],
                digest=final and final["state"],
            )
            verify(summary)
            r.put(folder / "verification.json", summary)
            return summary
        finally:
            for child in children:
                if child.poll() is None:
                    child.kill()
                child.wait(15)


def verify(row):
    case = row["case"]
    if case == "before_first":
        assert row["restarts"] == 1 and row["resumed"] == 0
        assert row["hold"] == "retry_no_progress" and not row["final"]
        assert len(row["intervention"]) == 1 and row["notices"] == ["intervention"]
        return
    held = case in ("repeat", "replay", "conflict", "signature")
    count = 0 if case in ("clean", "pause", "conflict", "signature") else 2 if case == "advanced" else 1
    assert row["restarts"] == row["resumed"] == count and not row["hold"]
    assert [d["action"] for d in row["decisions"]] == (
        ["RESTART_SAME"] * count + ["WAIT" if held else "CONTINUE"]
    )
    assert len(row["intervention"]) == row["notices"].count("intervention") == int(held)
    assert row["final"] == (None if held else TOTAL)
    if held:
        assert row["decisions"][-1]["reason"] == (
            "retry_no_progress" if count else "unchanged_input_conflict"
        )
    for index, decision in enumerate(row["decisions"][1:]):
        assert decision["high_water"] == FAILURES[case][index]
        assert decision["loaded"] == 24 and decision["first"] == 25


def suite(root, *, check_only):
    """Compare each emitted worker update to the uninterrupted pair."""
    from experiments.job_cycle.verify import check_worker

    if not check_only:
        root.mkdir(parents=True)
        for name in FAILURES:
            with (root / f"{name}.log").open("x") as log:
                subprocess.run(
                    [sys.executable, "-B", "-m", "experiments.job_cycle.retry",
                     str(root / name), name],
                    cwd=r.ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                )
            print("checked", name, flush=True)
    expected = {}
    for rank in (0, 1):
        for x in r.lines(root / "clean" / f"worker-{rank}.jsonl"):
            if x["event"] != "update":
                continue
            sample = expected.setdefault(x["step"], dict(x, losses=[None] * 6))
            for i, loss in zip(x["indices"], x["losses"], strict=True):
                sample["losses"][i] = loss
    assert len(expected) == TOTAL
    rows, checked = [], 0
    for name in FAILURES:
        folder = root / name
        row = r.read(folder / "verification.json")
        assert row["case"] == name
        verify(row)
        desk = r.read(folder / "desk/desk.json")
        assert not desk["devices"] and not desk["transfers"]
        delivered = list(desk["deliveries"].values())
        assert [n["kind"] for n in delivered] == row["notices"]
        assert all(n["channel"] == "user" and n["route"] == "slurm" for n in delivered)
        mailbox = folder / "user-inbox.jsonl"
        assert (r.lines(mailbox) if mailbox.exists() else []) == row["intervention"]
        assert [n["text"] for n in delivered if n["kind"] == "intervention"] == [
            n["text"] for n in row["intervention"]
        ]
        site = folder / "site.jsonl"
        for cmd in r.lines(site) if site.exists() else ():
            assert cmd["rc"] == 0 and cmd["allocation"] == row["allocation"]
            assert cmd["command"].startswith(("SOP3:HELP:", "SOP3:IMPACT:"))
        if name == "before_first":
            assert r.read(folder / "hold.json")["owner"] == "user"
            new = folder / "epoch-1"
            assert r.read(new / "manifest.json")["restart"]["high_water"] == 30
            for rank in (0, 1):
                start, exit_event = r.lines(new / f"events/{rank}.jsonl")
                assert start["pid"] == exit_event["pid"] and exit_event["code"]
                assert [x["event"] for x in r.lines(new / f"worker-{rank}.jsonl")] == [
                    "restored", "layout"
                ]
        if row["final"]:
            assert row["digest"] == expected[TOTAL]["state"]
        for decision in row["decisions"]:
            n = decision["epoch"]
            d = folder / f"epoch-{n}" if n else folder
            layout = r.read(d / "allocation.json")
            assert r.read(d / "cm-plan.json")["action"] == decision["action"]
            for rank in (0, 1):
                updates = check_worker(d, rank, layout, expected)
                assert updates[-1]["step"] == decision["common"]
                checked += len(updates)
        rows.append(row)
    proof = dict(cases=len(rows), checked_rank_updates=checked, runs=rows)
    if check_only:
        assert proof == r.read(root / "summary.json")
    else:
        r.put(root / "summary.json", proof)
    print(f"{len(rows)} cases, {checked} rank updates match the clean run")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("case", choices=[*FAILURES, "all", "check"])
    args = cli.parse_args()
    logging.disable(logging.INFO)
    if args.case in ("all", "check"):
        suite(args.folder.resolve(), check_only=args.case == "check")
    else:
        print(json.dumps(run(args.folder.resolve(), args.case)))
