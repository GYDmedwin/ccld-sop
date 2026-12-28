"""Run the patched CM loop offline. External effects are replaced at their boundaries."""

from collections import Counter
import csv, io, json, logging, os, shutil, sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = (ROOT.parent / "outputs").resolve()
RUNTIME = OUTPUT / "CCLD-Runtime"
sys.path[:0] = [str(ROOT / ".build"), str(ROOT), str(RUNTIME / "cc-runtime")]
from cluster_manager.controller import distributed_job_manager as cm
from cluster_manager.event.event_bus import Event, EventType
from cluster_manager.monitor.checkpoint_evidence import checkpoint_event
from cluster_manager.runtime.run_state_manager import RunState


def read(f):
    return json.loads(f.read_text())


def lines(f):
    return [json.loads(line) for line in f.read_text().splitlines()]


def put(f, obj):
    f.write_text(json.dumps(obj) + "\n")


def append(f, row):
    with f.open("a") as fp:
        print(json.dumps(row), file=fp)


class Site:
    """Recorded job inventory. Never calls a command on a node or scheduler."""

    def __init__(self, active, assigned, passed=(), failed=()):
        self.active = list(active)
        self.assigned = list(assigned)
        self.passed = set(passed)
        self.failed = set(failed)
        self.pool_lock = RLock()
        self.detector = self
        self.bl_mgr = self
        self.banned = set()
        self.snapshots = []
        self.probes = 0

    def allocate_nodes(self, nodes, required_count):
        return SimpleNamespace(
            healthy_nodes=set(nodes) - self.banned,
            rejected_nodes=set(nodes) & self.banned,
        )

    def start_monitor(self):
        pass

    def get_current_snapshot(self):
        # The real log handler asks for a site snapshot before recording an
        # iteration. An isolated replay has no scheduler snapshot to supply.
        return None

    def add_current_snapshot_param(self, **facts):
        self.snapshots.append(facts)

    def get_job_nodes(self, verbose=False):
        return True, self.assigned

    def abnormal_nodes(self):
        return []

    def normal_nodes(self):
        return self.assigned

    def backup_nodes(self):
        return [h for h in self.assigned if h not in self.active]

    def run_nhc(self, hostfile):
        self.probes += 1
        nodes = set(Path(hostfile).read_text().splitlines())
        return (
            sorted(nodes & self.passed),
            sorted(nodes & self.failed),
            nodes <= self.passed | self.failed,
        )


def manager(root, site):
    """Construct and initialize the actual controller without starting its hardware."""
    m = object.__new__(cm.DistributedJobManager)
    m.workspace_dir = m.hostfile = str(root)
    m.job_name = read(root / "manifest.json")["job"]
    m.runtime_args = {"slots_per_node": 8}
    m.event_bus = cm.EventBus()
    m.slurm_mgr = site
    m.ctx = m.log_monitor = None
    ctx = SimpleNamespace(
        run_state=RunState.RUNNING,
        job_name=m.job_name,
        local_notify=None,
        node_pool_proxy=site,
    )
    with patch.dict(
        os.environ, CCLD_SOP_DIR=str(root), CCLD_SOP_Q2="plan"
    ), patch.multiple(
        cm,
        NodePool=Mock(),
        NodePoolProxy=Mock(return_value=site),
        RuntimeContext=Mock(return_value=ctx),
        LogMonitor=Mock(),
    ):
        m._init_components()
    return m


def tick(m):
    m.ctx.sop_inbox.next_poll = 0
    cmd = m._next_command()
    assert cmd in (cm.JobCommand.PUBLISH_PLAN, cm.JobCommand.NONE), cmd
    assert m._execute(cmd) == cm.JobCommand.NONE
    return read(m.ctx.sop_planner.path), cmd.name


def create_inbox(root, meta, domain):
    put(root / "manifest.json", meta)
    put(root / "domain.json", domain)
    for k in ("events", "watch", "steps"):
        (root / k).mkdir()


def restore_inputs(d, root):
    meta = read(d / "manifest.json")
    create_inbox(root, meta, read(d / "domain.json"))
    active = []
    for f in (d / "events").glob("*.jsonl"):
        for row in lines(f):
            # Cut at the last active observation, before planned teardown.
            if row.get("planned"):
                continue
            if row["kind"] == "process_start":
                active.append(row["host"])
            append(root / "events" / f.name, row)
    for f in (d / "steps").glob("*.jsonl"):
        shutil.copyfile(f, root / "steps" / f.name)
    if (d / "watch/watch.jsonl").exists():
        shutil.copyfile(d / "watch/watch.jsonl", root / "watch/watch.jsonl")
    return sorted(set(active))


def mixed(d, root, health=True):
    active = restore_inputs(d, root)
    site = Site(active, active, active if health else [])
    m = manager(root, site)
    config = read(d / "manifest.json")
    for line in (d / "train.log").read_text().splitlines():
        evt = checkpoint_event(line)
        if evt:
            m.event_bus.publish(
                Event(EventType.LOG_MONITOR, dict(**m.ctx.sop_inbox.binding, **evt))
            )
    # The archive retains only metadata. Substitute only the filesystem listing.
    files = (
        read(d / "checkpoint-files.json")
        if (d / "checkpoint-files.json").exists()
        else {}
    )

    def listing(p):
        assert p.parent == Path(config["checkpoint"]).resolve()
        return [
            f
            for f, n in files.items()
            if Path(f).parent == Path(p.name) and f.endswith(".distcp") and n > 0
        ]

    with patch("cluster_manager.runtime.sop.checkpoint_files", listing):
        plan, _ = tick(m)
    return plan, read(root / "cm-status.json")


def restore_rdma(d, root):
    active = restore_inputs(d, root)
    for pattern in ("worker-*.jsonl", "transport-*.jsonl", "collective-*.jsonl"):
        for f in d.glob(pattern):
            if pattern.startswith("transport"):
                # Filter injection ground truth. Only endpoint evidence remains.
                with (root / f.name).open("w") as out:
                    for x in lines(f):
                        if x["event"] not in ("inject", "partial_write", "flush_seen"):
                            print(json.dumps(x), file=out)
            else:
                shutil.copyfile(f, root / f.name)
    return active


def rdma(d, root):
    active = restore_rdma(d, root)
    site = Site(active, active)
    plan, _ = tick(manager(root, site))
    status = read(root / "cm-status.json")
    assert site.probes == 0 and status["step_evidence"]["common_update"] == 96
    # Compare to the observer only after inference.
    assert status["transport_health"] == read(d / "cm-status.json")["transport_health"]
    return plan, status


def restore_dp(d, root, watch=None):
    """Load runtime inputs independently of the Slurm resource snapshot."""
    b = read(d / "state.json")
    begin = {k: b[k] for k in ("job", "attempt", "epoch")}
    domain = read(d / "domain-0.json")
    create_inbox(root, begin, domain)
    put(root / "domain-0.json", domain)
    put(root / "state.json", b)
    identity = {}
    for rank, host in enumerate(b["hosts"]):
        pid = b["pids"][str(rank)]
        instance = f"{b['attempt']}/{rank}/{pid}"
        identity[rank] = dict(**begin, rank=rank, pid=pid, host=host, instance=instance)
        append(
            root / f"events/{rank}.jsonl", dict(**identity[rank], kind="process_start")
        )
    end = read(d / "process_exit.json")
    append(root / f"events/{end['rank']}.jsonl", {**identity[end["rank"]], **end})
    if watch is None:
        watch = lines(d / "watch/watch.jsonl")
    for msg in watch:
        append(root / "watch/watch.jsonl", {**begin, **msg})
    return b, end


def dp(d, root):
    b, _ = restore_dp(d, root)
    # Reuse only the scheduler resource snapshot, never the archived plan or requested action.
    (receipt,) = [e for e in lines(d / "decisions.jsonl") if e["event"] == "readback"]
    assigned = receipt["allocation"]
    assert (
        receipt["job_receipt"]["JobId"] == str(b["job"])
        and receipt["job_receipt"]["JobState"] == "RUNNING"
    )
    passed = [
        h
        for h in assigned
        if receipt["node_states"][h] == "ALLOCATED" and receipt["gres"][h] == "gpu:8"
    ]
    m = manager(root, Site(b["hosts"], assigned, passed))
    plan, _ = tick(m)
    assert m.ctx.sop_planner.dp.phase == "WAITING_CAPACITY"
    # This comparison is post-decision. Shrink remains in the original DP controller.
    old = read(d / "plan.json")
    if old["mode"] == "replace":
        assert plan["action"] == "REPLACE" and plan["scope"] == "pilot_dp_group", plan
        assert plan["target"] == [old["rank_to_host"][str(i)] for i in b["members"]]
        assert plan["from_step"] + 1 == old["replay"]
    else:
        assert old["mode"] == "shrink" and plan["reason"] == "no_authorized_spare", plan
        assert plan["single_dp_shrink_feasible"]
    return plan, old["mode"]


def replay():
    def run(fn, d, *args):
        with TemporaryDirectory() as tmp:
            return fn(d, Path(tmp), *args)

    def row(d, p, detail):
        return dict(
            source=str(d.relative_to(OUTPUT)),
            action=p["action"],
            reason=p["reason"],
            scope=p["scope"],
            step=p["from_step"],
            replacement=",".join(sorted(set(p["target"]) - set(p["original"]))),
            observation=detail,
        )

    base = OUTPUT / "CCLD-RDMA-Balance/evidence"
    for d in sorted(base.glob("*/result/node-0/*")):
        if not d.is_dir():
            continue
        p, status = run(rdma, d)
        t = status["transport_health"]
        assert p["action"] == "CONTINUE" and t["performance"] == "observed"
        yield row(d, p, t["transport"] + "/" + t["training"])
    mixed_base = OUTPUT / "CCLD-Q1/evidence/result"
    for name in ("interrupted", "resume", "control"):
        d = mixed_base / name
        p, s = run(mixed, d)
        n = s["step_evidence"]["common_update"]
        if name == "interrupted":
            assert (
                n == 10
                and p["action"] == "RESTART_SAME"
                and p["from_step"] == 8
                and p["target"] == p["original"]
            ), p
        else:
            assert p["action"] == "CONTINUE" and n == 19
            if name == "resume":
                assert s["loaded"] == 8 and s["first_after_load"] == 9
        yield row(d, p, f"common_update={n}")
    paths = sorted((OUTPUT / "CCLD-Reserve/evidence").glob("*/*/[ac]/state.json"))
    paths += sorted((OUTPUT / "CCLD-Duel/evidence").glob("*/[ab]/state.json"))
    for f in paths:
        p, old = run(dp, f.parent)
        yield row(f.parent, p, "prior_single_dp=" + old)


def main():
    if not __debug__:
        raise ValueError("enable assertions")
    logging.disable(logging.WARNING)
    records = list(replay())
    assert len(records) == 67
    result = io.StringIO()
    out = csv.DictWriter(result, fieldnames=records[0], lineterminator="\n")
    out.writeheader()
    out.writerows(records)
    target = ROOT / "results/replay.csv"
    if "--check" in sys.argv:
        assert result.getvalue() == target.read_text()
    else:
        target.write_text(result.getvalue())
    print(len(records), dict(Counter(x["action"] for x in records)))


if __name__ == "__main__":
    main()
