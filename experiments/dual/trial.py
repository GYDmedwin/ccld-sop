"""Drive two independent CMs. The driver sets arrivals, never node assignments."""
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import time

import expand
import inventory
import rigid
from boundary import BoundaryHealth
from live import manager, tick, Event, EventType
from adapters.sharing import Sharing
from adapters.metastack.shared import Shared
from cluster_manager.node_management.slurm_manager import SlurmMgr

BASE = Path(__file__).resolve().parent
A, B = ["v0001", "v0002"], ["v0003", "v0004"]
now = time.monotonic_ns


def read(path):
    return json.loads(path.read_text())


def wait(until):
    time.sleep(max(0, (until - now()) / 1e9))


def actor(site, name, placement=None):
    root = Path.cwd() / name
    shutil.copytree(BASE / name, root)
    if placement:
        for path in (root / "events").glob("*.jsonl"):
            row = read(path)
            path.write_text(json.dumps(dict(row, host=placement[row["rank"]])) + "\n")
    else:
        folder = Path("ckpt/iter_0000089")
        folder.mkdir(parents=True)
        (folder / "fixture.pt").write_bytes(b"metadata only")
    m = manager(root, site)
    m.slurm_mgr = site.client
    inbox = m.ctx.sop_inbox
    if not placement:
        inbox._transport_health = BoundaryHealth()
    kind = "checkpoint_loaded" if placement else "checkpoint_saved"
    m.event_bus.publish(Event(EventType.LOG_MONITOR,
                              dict(**inbox.binding, type=kind, iteration=89,
                                   path=str(inbox.view.checkpoint))))
    tick(m)
    return m


def fault(at, job):
    wait(at)
    return rigid.run(job, B, "rigid", Path("rigid"))


def review(host, pause_ns):
    end = now() + 10_000_000_000
    while now() < end:
        note = inventory.report(host, "PULSE") or ""
        if inventory.inspect(host) and note.startswith("SOP2/SUSPECT/"):
            break
        time.sleep(.04)
    else:
        raise TimeoutError((host, note))
    check = inventory.check(host)
    start = now()
    wait(start + pause_ns)
    assert inventory.inspect(host)
    sent = now()
    status = check.report("PASS")
    assert status.startswith(("SOP2/READY/", "SOP2/LEASED/", "SOP2/IN_USE/")), status
    return dict(host=host, generation=check.generation, start_ns=start,
                submit_ns=sent, done_ns=now(), state=status)


def choose(m, sharing):
    stop = now() + 9_000_000_000
    while now() < stop:
        plan, _ = tick(m)
        if sharing.hold:
            raise RuntimeError(sharing.hold)
        if sharing.approval or not (sharing.pending or sharing.move):
            return plan
        if sharing.stage == "QUEUED" and not sharing.grant:
            # Running job keeps training while the request is queued. Its
            # checkpoint does not advance during the handover experiment.
            return plan
        time.sleep(.035)
    raise TimeoutError("no decision")


def run(case, out):
    policy, delay = case.split("-")
    expand.isolate()
    expand.gpu = True
    assert policy in ("legacy", "dual", "guard")
    assert int(os.environ["SOP_PROTECT"]) == int(policy == "guard")
    job = expand.reserve("mixed", ",".join(A), 2)
    other = expand.reserve("rigid", ",".join(B), 2)
    standby = inventory.enroll()
    assert standby == ["v0005"]
    client = SlurmMgr("mixed", "", str(Path.cwd() / "hosts"), job)
    site = rigid.Pool(client, A)
    m = actor(site, "before")
    p = m.ctx.sop_planner
    health = p.last_health
    assert health["common"] == p.view.candidate() == 89
    assert health["transport"] == "frames_repaired" and health["performance"] == "observed"
    (source,) = {p.view.instances[e["fault_rank"]]["host"] for e in health["repairs"]}
    (rail,) = {e["primary"] for e in health["repairs"]}
    port = Shared(client, A, p.view.attempt, 0)
    s = Sharing(p, port, job, dual=(policy != "legacy"), budget_ms=90000,
                profile=dict(profile=f"rail{rail}", bottleneck_host=source,
                             history=read(BASE / "history.json")))
    results = dict(case=case, job=job, peer=other, source=source, standby=standby)

    def retire(activation):
        assert activation["request"] == s.grant["request"] and activation["checkpoint"] == 89
        # Simulated supervisor retirement, no real processes in the private GRES.
        return [v["instance"] for v in p.view.instances.values()]

    def launch(activation):
        assert activation["epoch"] == 1
        timer = read(BASE / "timing.json")
        wait(t0 + timer["common_ns"])
        new = actor(site, "after", activation["hosts"])
        inbox = new.ctx.sop_inbox
        assert inbox.view.steps.updated == 90 and inbox.view.loaded == 89
        results["resumed_ns"] = now()
        digests = {int(k): tuple(v) for k, v in read(BASE / "digests.json").items()}
        return activation["request"], inbox, digests

    try:
        s.bind_checkpoint(retire, launch)
        start = now()
        plan = choose(m, s)
        t0 = now()
        results.update(plan=plan, benefit=p.last_benefit, started_ns=start, branch_ns=t0,
                       stage=s.stage, grant=s.grant, submitted=bool(s.move))
        print("DECIDED", case, plan["action"], p.last_benefit["verdict"], s.stage, flush=True)
        with ThreadPoolExecutor(max_workers=1) as pool:
            peer = pool.submit(fault, t0 + int(delay)*10**9, other) if int(delay) else None
            if s.approval:
                s.handover(plan)
                results["released_ns"] = now()
                results["review"] = review(source, read(BASE / "timing.json")["check_ns"])
                print("REVIEW", results["review"], flush=True)
            else:
                assert not s.grant and plan["action"] == "CONTINUE"
            results["rigid"] = peer.result() if peer else None
            if s.move and not s.grant:
                assert s.port.status(s.move) == "QUEUED"
                s.cancel("end_of_observation")
        results["allocations"] = [expand.inspect(j)[1] for j in (job, other)]
        x, y = map(set, results["allocations"])
        assert not x & y and len(x) == len(y) == 2
        (out / "trial.json").write_text(json.dumps(results, indent=2)+"\n")
        print("COMPLETE", case, results["allocations"], flush=True)
    finally:
        s.close()
        for folder in ("before", "rigid"):
            for path in (Path(folder) / "capacity.jsonl", Path(folder) / "cm-status.json"):
                if path.is_file():
                    shutil.copyfile(path, out / (folder + "-" + path.name))


if __name__ == "__main__":
    logging.disable(logging.INFO)
    run(sys.argv[1], Path(os.environ["OUT"]))
