"""Run the unmodified Hygon CM controller on a bounded allocation snapshot.

The log-monitor input, NHC, scheduler queries and launcher are fixtures. The
state machine and actual slots files determine the reported action. A separate
interpreter keeps the CM singleton, configuration and audit hook case-local.
"""
import contextlib
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "cm_live"
if not ARCHIVE.is_dir():
    ARCHIVE = HERE.parents[2] / "outputs/CCLD-Standby/cm_live"
COMMIT = "ea2a1d1e95f3c524bcf1fdf74d382ec351ea8e3b"
MANIFEST = "c048a7de3c896005d0c43a693db835669a622374a30fa58c7e27e50af832a6f3"
BRIDGE = "33a3899fbb10236d6d9ce6ac1e0ea52579b2acd3f387950bd55a57a6d8b2d910"


def _verified_files():
    def check(name, checksum):
        if hashlib.sha256((ARCHIVE / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"CM checksum mismatch: {name}")
        return name

    paths = [check("SHA256SUMS", MANIFEST), check("cm_live.py", BRIDGE)]
    for line in (ARCHIVE / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split()
        paths.append(check(name, checksum))
    return paths


def stage(folder):
    """Bundle this driver plus the pinned CM source, notices and bridge."""
    target = Path(folder)
    files = _verified_files()
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(__file__, target / "upstream.py")
    for name in files:
        dst = target / "cm_live" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ARCHIVE / name, dst)


def decide(nodes, victim, *, spare=None, job_id="101", rank=None, event="root_cause",
           health="pass", exit_code=None):
    """Supply ordered active hosts (8 slots each) and at most one owned spare.

    A missing root_cause host is passed through as missing, even with a rank.
    Health applies to the victim after the event, only when CM probes it.
    No host is borrowed or added. WAIT means the native allocation still has
    no launch after a complete health recheck and retry.
    """
    if isinstance(nodes, str) or health not in ("pass", "fail", "unknown"):
        raise ValueError("expected host list and pass, fail or unknown health")
    nodes = list(nodes)
    if not nodes or (victim is not None and victim not in nodes) or spare in nodes:
        raise ValueError("invalid placement")
    if rank is not None and (type(rank) is not int or not 0 <= rank < len(nodes) * 8
                             or victim is not None and nodes[rank // 8] != victim):
        raise ValueError("rank inconsistent with active slots")
    if event not in ("root_cause", "normal", "hang", "global_rank", "node"):
        raise ValueError("unsupported monitor event")
    if exit_code is not None and (type(exit_code) is not int or event in ("normal", "hang")):
        raise ValueError("expected numeric exit code for an exit event")
    if (event == "global_rank" and rank is None) or (event == "node" and victim is None):
        raise ValueError("missing fault location")
    case = dict(nodes=nodes, victim=victim, spare=spare, job_id=str(job_id), rank=rank,
                event=event, health=health, exit_code=exit_code)
    process = subprocess.run([sys.executable, "-I", "-B", "-S", str(Path(__file__).resolve())],
                             input=json.dumps(case), capture_output=True, text=True, timeout=20)
    if process.returncode:
        raise RuntimeError("isolated CM failed: " + process.stderr[-2000:])
    return json.loads(process.stdout)


def _run(wd, bridge, nodes, victim, spare, job_id, rank, event, health, exit_code):
    allocation = nodes + ([] if spare is None else [spare])
    bridge.require(bridge.valid_nodes(allocation) and job_id.isdecimal(), "bad allocation")
    n = len(nodes)
    model, hosts, batch = wd / "model.json", wd / "hosts", wd / "fixture.sbatch"
    model.write_text(json.dumps({"tensor-model-parallel-size": 1, "pipeline-model-parallel-size": 1,
                                 "expert-model-parallel-size": 1, "expert-tensor-parallel-size": 1,
                                 "context-parallel-size": 1, "global-batch-size": 8*n, "micro-batch-size": 1}))
    hosts.write_text("\n".join(allocation) + "\n")
    batch.write_text(f"#SBATCH -J testjob\n#SBATCH -N {len(allocation)}\n")
    os.environ.clear()
    os.environ.update(WORK_DIR=str(wd), CLUSTER_SCHEDULE="SLURM", ENABLE_HW_CHECK="false",
                      MEGATRON_SCRIPT_PATH=str(model))
    sys.argv = ["main.py", "--nodes_num", str(n), "--slots", "8", "--exec", str(model),
                "--hostfile", str(hosts), "--job_name", "testjob", "--job_id", job_id,
                "--sbatch_script", str(batch)]
    expr = ",".join(allocation)
    replies = {f"squeue -j {job_id} -n testjob -h -o '%j'": "testjob",
               f"squeue -j {job_id} -h -o '%N'": expr,
               "scontrol show hostname " + expr: "\n".join(allocation)}
    queries, launches, stops, events, probes, alerts, retries = [], [], [], [], [], [], []

    class Commands:
        @staticmethod
        def execute_command(cmd, **kwargs):
            queries.append(cmd)
            return 0, replies[cmd]

    class Notify:
        def __init__(self, *args, **kwargs):
            pass

        def send_feishu_alert(self, *args, **kwargs):
            alerts.append(1)

    class Launcher:
        def start(self, path, slots_file):
            lines = Path(slots_file).read_text().splitlines()
            members = [line.split()[0] for line in lines]
            bridge.require(lines == [f"{x} slots=8" for x in members], "bad slots")
            launches.append(members)
            return 0, members

        def stop(self, path):
            stops.append(1)
            return 0, []

    class NHC:
        def run_nhc(self, path):
            hosts = Path(path).read_text().splitlines()
            affected = [h for h in hosts if stops and h == victim and health != "pass"]
            passed = [h for h in hosts if h not in affected]
            failed = affected if health == "fail" else []
            ok = not (affected and health == "unknown")
            probes.append(dict(file=Path(path).name, passed=passed, failed=failed, ok=ok))
            return passed, failed, ok

    class Monitor:
        def __init__(self, event_bus, job_name, slots_per_node):
            self.bus = event_bus

        def publish(self, payload):
            events.append(payload)
            self.bus.publish(Event(EventType.LOG_MONITOR, payload))

        def start(self):
            members = launches[-1]
            bridge.require(len(set(members)) == len(members) == n and set(members) <= set(allocation),
                           "invalid CM placement")
            bridge.require(len(launches) > 1 or members == nodes, "initial slots differ from snapshot")
            self.publish({"type": "normal"})
            if len(launches) == 1 and event != "normal":
                if event == "hang":
                    self.publish({"type": "hang"})
                else:
                    data = dict(type=event, rank=rank)
                    if exit_code is not None:
                        data["exit_code"] = exit_code
                    if event == "root_cause":
                        data["host"] = victim or ""
                    else:
                        data["fault_info"] = victim if event == "node" else rank
                    self.publish({"type": "exit", "data": data})

        def stop(self):
            pass

    bridge.isolate("executor.cmd_executor", CmdExecutor=Commands)
    bridge.isolate("platform.notify", Notify=Notify)
    bridge.isolate("launcher.launcher_factory", create_launcher=Launcher)
    bridge.isolate("launcher.fault_detection", FaultDetection=NHC)
    bridge.isolate("monitor.log_monitor", LogMonitor=Monitor)
    sys.path.insert(0, str(ARCHIVE / "upstream/hcu-training-reliability"))
    from cluster_manager import main as entry
    from cluster_manager.event.event_bus import Event, EventType
    from cluster_manager.monitor import nhc_monitor
    from cluster_manager.node_management.node_blacklist_manager import BlacklistManager
    from cluster_manager.runtime.job_state_machine import JobCommand

    class EndOfRetry(Exception):
        pass

    class RetryClock:
        @staticmethod
        def sleep(seconds):
            if seconds != 60:
                raise RuntimeError("unexpected sleep")
            retries.append(seconds)
            if len(retries) > 1:
                raise EndOfRetry

    # Only skip wall-clock polling and terminate once the native command
    # chain has drained. Allocation, recovery and event dispatch are unchanged.
    manager = None

    class Controller(entry.DistributedJobManager):
        def run(self):
            nonlocal manager
            manager = self
            self.event_bus.get_event = lambda timeout: self.event_bus.get_event_nowait()
            super().run()

        def _next_command(self):
            if launches and self.event_bus._queue.empty():
                self.stop()
                return JobCommand.NONE
            return super()._next_command()

    entry.DistributedJobManager = Controller
    nhc_monitor.NodePoolProxy.start_monitor = lambda self: None
    nhc_monitor.time = RetryClock
    waiting = False
    try:
        try:
            entry.main()
        except EndOfRetry:
            waiting = True
        trace = [{k: v for k, v in row.items() if k != "timestamp"}
                 for row in manager.state_machine._flow_trace]
        excluded = sorted(manager.ctx.node_pool_proxy.abnormal_nodes())
        state = manager.ctx.run_state.name
    finally:
        BlacklistManager.reset_instance()
    bridge.require(launches and all(q in replies for q in queries) and
                   not any(row["error"] for row in trace), "unexpected CM execution")
    manual = any(msg.startswith("Manual intervention required") for row in trace for msg in row["extra"])
    if waiting:
        bridge.require(len(stops) == len(launches) == 1 and state == "RECOVERING", "unexpected wait")
        action = "WAIT"
    elif manual:
        action = "REVIEW"
    elif stops:
        bridge.require(len(launches) == 2 and state == "RUNNING", "incomplete restart")
        action = "RESTART" if launches[0] == launches[-1] else "REPLACE"
    else:
        action = "CONTINUE"
    return dict(action=action, hosts=[] if waiting or manual else launches[-1], excluded=excluded,
                trace=trace, events=events, launches=launches, launch_stops=len(stops),
                final_state=state, allocation=allocation, job_id=job_id, simulated_queries=queries,
                simulated_probes=probes, intercepted_notifications=len(alerts), retry_delays_s=retries,
                post_event_health=health, retry_limit_reached=waiting,
                upstream_commit=COMMIT, manifest_sha256=MANIFEST, real_training=False, real_drain=False)


if __name__ == "__main__":
    _verified_files()
    sys.path.insert(0, str(ARCHIVE))
    import cm_live

    sys.addaudithook(cm_live.guard)
    logging.basicConfig(level=logging.CRITICAL)
    case = json.load(sys.stdin)
    with tempfile.TemporaryDirectory(prefix="role-cm-") as tmp, contextlib.redirect_stdout(sys.stderr):
        wd = Path(tmp).resolve()
        os.chdir(wd)
        result = _run(wd, cm_live, **case)
    print(json.dumps(result))
