"""One job controller and one local supervisor on each host of a private Slurm step."""

from contextlib import closing
from pathlib import Path
from dataclasses import asdict
import hashlib
import json
import os
import socket
import subprocess
import sys
import time

from adapters.checkpoints import FencedGroup
from adapters.coordination import Coordination
from adapters.megatron_elastic import groups, catalogue
from live import Step, manager, tick, Event, EventType

ROOT = Path("result").resolve()
SHARED = Path(os.environ["SHARED"])
HOSTS = os.environ["EXPECTED_PAIR"].split(",")
HOST = socket.gethostname().split(".")[0]
INDEX = int(os.environ["SLURM_PROCID"])
ATTEMPT = os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"]
CONFIG = dict(
    tp=4,
    pp=2,
    batch=int(os.environ.get("ELASTIC_GLOBAL_BATCH", "12")),
    sequence=64,
    width=256,
    save=2,
    fault=3,
    end=6,
)
assert CONFIG["batch"] in (8, 12)
if os.environ.get("TRIO"):
    assert HOSTS == os.environ["TRIO"].split(",")[:2]
    assert os.environ["TRIO"].split(",")[INDEX] == HOST
else:
    assert HOSTS[INDEX] == HOST and len(HOSTS) == 2


def write(file, x):
    file.write_text(json.dumps(x, allow_nan=False) + "\n")


def read(file):
    return json.loads(file.read_text())


def wait(file, timeout=165):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            value = file.read_text()
            if value.endswith("\n"):
                return json.loads(value)
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        time.sleep(0.06)
    raise TimeoutError(file)


def file_digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


class Supervisor:
    def __init__(self):
        self.children = {}
        self.lost = {}
        self.ready = {}
        self.files = {}

    def close(self):
        for child in self.children.values():
            if child.poll() is None:
                child.kill()
            child.wait(timeout=12)

    def check(self):
        if self.files:
            if any(file_digest(path) != value for path, value in self.files.items()):
                raise ValueError("checkpoint changed")
        return dict(host=HOST, blocked=list(self.lost), files=len(self.files))

    def launch(self, cmd):
        assert not self.children and cmd["attempt"] == ATTEMPT
        phase = cmd["phase"]
        assert phase in ("control", "old", "new", "reference", "full")
        self.path = ROOT / phase
        self.path.mkdir()
        write(self.path / "command.json", cmd)
        self.ready = {}
        for rank, (host, device) in enumerate(zip(cmd["hosts"], cmd["devices"])):
            if host != HOST:
                continue
            assert (
                str(int(device)) == device
                and 0 <= int(device) < 8
                and device not in self.lost
            )
            env = dict(
                os.environ,
                LOCAL_RANK=device,
                RANK=str(rank),
                WORLD_SIZE=str(len(cmd["hosts"])),
                MASTER_PORT=str(
                    int(os.environ["MASTER_PORT"])
                    + ["control", "old", "new", "reference", "full"].index(phase)
                ),
                LD_PRELOAD=os.environ["CCLD_LIB"],
                OUT=str(self.path),
            )
            with (self.path / f"worker-{rank}.log").open("x") as out:
                self.children[rank] = subprocess.Popen(
                    [sys.executable, "-B", "-u", "worker.py"],
                    env=env,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                )
        rows = self.collect("proof" if phase in ("new", "full") else "rank")
        if phase in ("control", "reference"):
            self.join()
        if phase == "old" and rows:
            saved = sorted((row["saved"] for row in rows), key=lambda s: s["index"])
            assert [s["index"] for s in saved] == list(
                range(CONFIG["tp"] * CONFIG["pp"])
            )
            write(Path("save") / "shards.json", [s["digest"] for s in saved])
            folder = Path("save") / f'iter_{CONFIG["save"]:07d}'
            self.files = {
                file: file_digest(file) for file in sorted(folder.glob("*.pt"))
            }
            assert len(self.files) == CONFIG["tp"] * CONFIG["pp"]
        return rows

    def collect(self, label, timeout=145):
        deadline = time.monotonic() + timeout
        pending = set(self.children)
        while pending:
            for rank in list(pending):
                child = self.children[rank]
                file = self.path / f"{label}-{rank}.json"
                if file.exists():
                    row = read(file)
                    if (row["rank"], row["pid"], row["host"]) != (
                        rank,
                        child.pid,
                        HOST,
                    ):
                        raise RuntimeError("worker binding")
                    self.ready[rank] = row
                    pending.remove(rank)
                elif child.poll() is not None:
                    raise RuntimeError(f"rank {rank} exited early {child.returncode}")
            if time.monotonic() > deadline:
                raise TimeoutError(pending)
            time.sleep(0.025)
        return list(self.ready.values())

    def join(self):
        results = []
        for rank, child in self.children.items():
            rc = child.wait(timeout=35)
            row = self.ready[rank]
            if rc != self.lost.get(row["device"], 0):
                raise RuntimeError((rank, rc))
            results.append(
                dict(instance=row["instance"], rank=rank, code=rc, pid=child.pid)
            )
        self.children = {}
        write(self.path / "exit.json", results)
        return results

    def act(self, kind, value):
        print(HOST, kind, time.time(), flush=True)
        if kind == "launch":
            return self.launch(value)
        if kind == "fail":
            if value not in self.children:
                return []
            assert self.path.name == "old" and not self.lost
            child = self.children[value]
            row = self.ready[value]
            assert child.poll() is None and child.pid == row["pid"]
            # Scope the simulated device loss to one child and this launcher.
            child.kill()
            rc = child.wait(timeout=10)
            assert rc == -9
            self.lost[row["device"]] = rc
            write(
                self.path / "unavailable.json",
                dict(
                    host=HOST,
                    device=row["device"],
                    pid=child.pid,
                    rank=value,
                    code=rc,
                    pci=row["gpu_pci"],
                ),
            )
            return [
                dict(
                    rank=value, code=rc, device=row["device"], host=HOST, pid=child.pid
                )
            ]
        if kind == "inspect":
            return [self.check()]
        if kind == "retire":
            assert self.path.name == "old"
            assert sorted(x["instance"] for x in self.ready.values()) == sorted(
                instance
                for instance, h in zip(value["old_instances"], value["hosts"])
                if h == HOST
            )
            write(self.path / "stop.json", value)
            (self.path / "retire").touch()
            return self.join()
        if kind == "finish":
            assert self.path.name == "new"
            (self.path / "resume_ok").touch()
            rows = self.collect("rank")
            self.join()
            return rows
        raise ValueError(kind)


class Site(Step):
    def run_nhc(self, path):
        # Only the two step-local preflight checks and live supervisor receipts.
        requested = Path(path).read_text().splitlines()
        ok = set(requested) == set(self.checked) == set(HOSTS)
        return (requested, [], True) if ok else ([], [], False)

    def reconcile(self, request, allocation):
        ok, hosts = self.get_job_nodes()
        if not ok or set(hosts) != set(allocation) or request.attempt != ATTEMPT:
            raise ValueError("changed Slurm step")
        with (ROOT / "ownership.jsonl").open("a") as f:
            print(json.dumps(self.record), file=f)
        return self.record


def ident(row):
    return {
        k: row[k]
        for k in ("instance", "rank", "host", "device", "pid", "attempt", "epoch")
    }


def publish(root, site, rows, loaded):
    root.mkdir()
    for k in ("steps", "events", "watch"):
        (root / k).mkdir()
    axes = sorted({(a, tuple(g)) for row in rows for a, g in row["groups"].items()})
    assert tuple(x["rank"] for x in rows) == tuple(range(len(rows)))
    domain = dict(world_size=len(rows), groups=[dict(axis=a, ranks=g) for a, g in axes])
    write(root / "domain.json", domain)
    meta = dict(
        job="mixed",
        attempt=ATTEMPT,
        epoch=rows[0]["epoch"],
        step_receipts=True,
        checkpoint=str(Path("save").resolve()),
    )
    if loaded:
        meta.update(resume_step=loaded)
    write(root / "manifest.json", meta)
    for row in rows:
        name = row["instance"] + ".jsonl"
        write(root / "events" / name, dict(**ident(row), kind="process_start"))
        (root / "steps" / name).write_text(
            "".join(json.dumps(e) + "\n" for e in row["steps"])
        )
    m = manager(root, site)
    m.runtime_args = {"slots_per_node": 8}
    m.log_monitor.train_samples = CONFIG["end"] * CONFIG["batch"]
    assert all((r["loaded"] if loaded else r["saved"]) for r in rows)
    m.event_bus.publish(
        Event(
            EventType.LOG_MONITOR,
            dict(
                **m.ctx.sop_inbox.binding,
                type="checkpoint_loaded" if loaded else "checkpoint_saved",
                iteration=loaded or CONFIG["save"],
                path=meta["checkpoint"],
            ),
        )
    )
    tick(m)
    return m


def run(call, site=None, *, port=None):
    site = site or Site(HOSTS)
    assert site.get_job_nodes() == (True, HOSTS)
    old_cmd = dict(
        attempt=ATTEMPT,
        epoch=0,
        hosts=[h for h in HOSTS for _ in range(8)],
        devices=[str(i) for _ in HOSTS for i in range(8)],
        groups=groups(CONFIG["tp"], CONFIG["pp"], 2),
        config=CONFIG,
        checkpoint=0,
    )

    def launch_workers(cmd):
        rows = sorted(call("launch", cmd), key=lambda r: r["rank"])
        assert all(
            r["request"] == cmd["request"]
            and r["epoch"] == cmd["epoch"]
            and (r["host"], r["device"]) == (cmd["hosts"][i], cmd["devices"][i])
            for i, r in enumerate(rows)
        )
        assert len(rows) == len(cmd["hosts"])
        assert len({(r["host"], r["gpu_pci"]) for r in rows}) == len(rows)
        return rows

    if not CONFIG.get("online"):
        launch_workers(dict(old_cmd, phase="control", request="control"))
    rows = launch_workers(dict(old_cmd, phase="old", request="old"))
    root = ROOT / "job"
    old = publish(root, site, rows, False)
    p = old.ctx.sop_planner
    updated = []

    def reader(binding, directory, step):
        status = call("inspect", None)
        assert {x["host"] for x in status} == set(HOSTS) and all(
            x["files"] == 8 for x in status
        )
        blocked = {(x["host"], d) for x in status for d in x["blocked"]}
        budget = {(r["host"], r["device"]): r["free"] for r in rows}
        if not blocked <= set(budget):
            raise ValueError("unknown excluded device")
        budget.update(dict.fromkeys(blocked, 0))
        shot = catalogue(
            binding,
            rows,
            budget,
            step=step,
            end=CONFIG["end"],
            batch=CONFIG["batch"],
            tp=CONFIG["tp"],
            pp=CONFIG["pp"],
        )
        with (root / "catalogue.jsonl").open("a") as f:
            print(
                json.dumps(
                    dict(
                        checkpoint_id=shot.checkpoint_id,
                        devices=list(budget.items()),
                        profiles=[asdict(x) for x in shot.profiles],
                    )
                ),
                file=f,
            )
        return shot

    def retire(cmd):
        result = call("retire", cmd)
        stopped = tuple(x["instance"] for x in result)
        if CONFIG.get("online") and cmd["old_epoch"] == p.view.epoch:
            # The injection barrier stops the original group at its last receipt.
            steps = p.view.steps
            if not steps.issue and steps.common == steps.updated:
                return FencedGroup(stopped, steps.common, steps.samples, CONFIG["batch"])
        return stopped

    def launch(cmd):
        selected = cmd["partition"]
        new_rows = launch_workers(
            dict(cmd, phase="new", config=CONFIG, groups=selected["groups"])
        )
        new = publish(ROOT / "resumed", site, new_rows, cmd["checkpoint"])
        updated.append(new)
        return (
            cmd["request"],
            new.ctx.sop_inbox,
            {x["rank"]: x["loaded"] for x in new_rows},
        )

    job_id = port.scope[0] if port is not None else os.environ["SLURM_JOB_ID"]
    with closing(Coordination(p, port or site, job_id, budget_ms=1000)) as session:
        session.bind_checkpoint(retire, launch, elastic=reader)
        session.enable_execution()
        interrupted = time.monotonic()
        (failed,) = call("fail", int(os.environ["DROP_RANK"]))
        row = rows[failed["rank"]]
        assert failed["pid"] == row["pid"]
        with (root / "events" / (row["instance"] + ".jsonl")).open("a") as f:
            print(
                json.dumps(
                    dict(**ident(row), kind="process_exit", code=failed["code"])
                ),
                file=f,
            )
        tick(old)
        plan = read(p.path)
        print("PLAN", plan, flush=True)
        assert session.proof and not session.hold and not session.need
        write(ROOT / "proof.json", session.proof)
        if CONFIG.get("online"):
            # The resumed group can train while the original outbox drains.
            call("resume", None)
            pause = time.monotonic() - interrupted
    if CONFIG.get("online"):
        return (
            updated[0],
            rows,
            failed,
            pause,
            launch_workers,
            retire,
        )
    final = call("finish", None)
    (new,) = updated
    for row in final:
        with (ROOT / "resumed" / "steps" / (row["instance"] + ".jsonl")).open("a") as f:
            for x in row["steps"][1:]:
                print(json.dumps(x), file=f)
    tick(new)
    assert new.ctx.sop_inbox.view.steps.common == CONFIG["end"]
    print("JOB_VERIFIED", session.proof, flush=True)
    # Test-only replay with a separate loader AFTER the job has completed.
    actual = read(ROOT / "new" / "command.json")
    reference = launch_workers(dict(actual, phase="reference", request="reference"))
    checks = []
    for a, b in zip(sorted(final, key=lambda x: x["rank"]), reference):
        checks.append(
            dict(
                rank=a["rank"],
                loaded=a["loaded"] == b["loaded"],
                states={k: v == b["hashes"][k] for k, v in a["hashes"].items()},
                losses=a["losses"] == b["losses"],
                samples=a["samples"] == b["samples"],
            )
        )
    write(ROOT / "same-layout.json", checks)
    print("REFERENCE_COMPLETE", sum(x["loaded"] for x in checks), flush=True)


def main():
    supervisor = Supervisor()
    count = 0

    def call(kind, value):
        nonlocal count
        count += 1
        write(SHARED / f"cmd.{count}", dict(kind=kind, value=value))
        local = supervisor.act(kind, value)
        peer = wait(SHARED / f"ack.{count}")
        return local + peer

    try:
        if INDEX == 1:
            for i in range(1, 21):
                msg = wait(SHARED / f"cmd.{i}", 200)
                if msg["kind"] == "close":
                    break
                out = supervisor.act(msg["kind"], msg["value"])
                write(SHARED / f"ack.{i}", out)
        else:
            run(call)
            write(SHARED / f"cmd.{count+1}", dict(kind="close"))
    finally:
        supervisor.close()


if __name__ == "__main__":
    main()
