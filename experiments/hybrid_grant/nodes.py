"""One supervised agent on each host of the approved, bounded outer step."""

import json, os, re, socket, subprocess, sys, time, traceback
from pathlib import Path

SHARED = Path(os.environ["SHARED"])
HOSTS = os.environ["TRIO"].split(",")
ATTEMPT = os.environ["HYBRID_ATTEMPT"]
assert len(HOSTS) == len(set(HOSTS)) == 3
assert socket.gethostname().split(".")[0] == HOSTS[int(os.environ["SLURM_PROCID"])]


def get(path, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            raw = b""
        if raw.endswith(b"\n"):
            row = json.loads(raw)
            if row["attempt"] != ATTEMPT:
                raise RuntimeError("foreign attempt")
            if "error" in row:
                raise RuntimeError(row["error"])
            return row
        time.sleep(0.08)
    raise TimeoutError(path)


def put(path, **row):
    if path.exists() and path.stat().st_size:
        raise RuntimeError("repeated action at " + str(path))
    with path.open("w") as f:
        print(
            json.dumps(dict(row, attempt=ATTEMPT, reported_ns=time.time_ns())), file=f
        )


class PortUnavailable(RuntimeError):
    """A positive link-state observation, distinct from a probe I/O error."""


def probe():
    # No changes to the devices. Verify the whole physical host, independent
    # of the virtual GRES accounting. Avoid starting a GPU health workload.
    def run(*cmd):
        return subprocess.check_output(
            cmd, stderr=subprocess.STDOUT, timeout=8, text=True
        )

    hy = "/opt/hyhal/bin/hy-smi"
    assert os.environ["SLURM_STEP_GPUS"] == "0,1,2,3,4,5,6,7"
    quiet = run("bash", os.environ["PILOT"] + "/idle").strip()
    ps = run(hy, "--showpids")
    assert re.search(
        "No (KFD PIDs?|KFD processes|compute processes?|active PIDs?)", ps, re.I
    )
    mem = [
        int(s.split()[-1])
        for s in run(hy, "--showmeminfo", "vram").splitlines()
        if "Total Used Memory" in s
    ]
    assert len(mem) == 8 and max(mem) < 32
    ports = {}
    for i in range(4):
        p = Path("/sys/class/infiniband/shca_%d/ports/1" % i)
        ports[i] = {
            s: (p / s).read_text().strip()
            for s in ("state", "rate", "link_layer", "lid")
        }
        if ports[i]["state"] == "1: DOWN":
            raise PortUnavailable(f"shca_{i}:1")
        assert ports[i]["state"] == "4: ACTIVE" and int(ports[i]["lid"], 0) > 0
    return dict(
        status=quiet,
        kfd=0,
        vram_mib=mem,
        ports=ports,
        load=os.getloadavg(),
        wall_ns=time.time_ns(),
    )


def train(k, row):
    epoch = row["epoch"]
    assert type(epoch) is int and epoch in (0, 1)
    placement = row["placement"]
    assert placement[0] == HOSTS[0] and len(set(placement)) == 2
    assert (
        set(placement) <= set(HOSTS) and HOSTS[k] in placement and len(placement) == 2
    )
    stage = "resume" if epoch else "auto"
    trial = stage + "1"
    rank = placement.index(HOSTS[k])
    env = dict(
        os.environ,
        PHASE=stage,
        NODE_RANK=str(rank),
        MASTER_PORT=str(int(os.environ["MASTER_PORT"]) + epoch * 2),
        RDMA_PEER_IP=socket.gethostbyname(placement[1 - rank]),
    )
    assert env["RDMA_PEER_IP"] != env["RDMA_LOCAL_IP"]
    if epoch:
        assert re.fullmatch("[a-f0-9]{16}", row["request"])
        env["HYBRID_REQUEST"] = row["request"]
        if env.get("HG_ARM") == "stream":
            checkpoint = row["checkpoint"]
            assert type(checkpoint) is int and 89 <= checkpoint < 89 + int(env["WORK"])
            env["HYBRID_CHECKPOINT"] = str(checkpoint)
    else:
        assert placement == HOSTS[:2]
        if rank == 1:
            # Only the current worker's user-space QPs and switched sends.
            env.update(TEST_RAIL="0", TEST_BACKUP_GAP_US="4000")
            print(
                "INJECTION",
                HOSTS[k],
                env["TEST_RAIL"],
                env["TEST_BACKUP_GAP_US"],
                flush=True,
            )
    before = probe()
    print("BEGIN", trial, placement, flush=True)
    subprocess.run(
        ["timeout", "-k", "10", "275", sys.executable, "-B", "-u", "runner.py", trial],
        env=env,
        check=True,
    )
    ids = []
    for path in sorted(Path("result", trial, "events").glob("*.jsonl")):
        a, b = map(json.loads, path.read_text().splitlines())
        if a["host"] != HOSTS[k]:
            continue
        assert (
            a["instance"] == path.stem
            and a["kind"] == "process_start"
            and b["kind"] == "process_exit"
        )
        assert (
            a["epoch"] == epoch
            and a["attempt"] == ATTEMPT
            and b["code"] == 0
            and b["planned"]
        )
        assert all(
            a[name] == b[name]
            for name in ("host", "pid", "instance", "attempt", "epoch", "rank")
        )
        ids.append(a["instance"])
    assert len(ids) == len(set(ids)) == 8
    # Wait for context teardown and then check again before another phase.
    time.sleep(3)
    after = probe()
    print("JOINED", trial, len(ids), flush=True)
    return dict(epoch=epoch, instances=ids, preflight=before, idle=after)


def worker():
    k = int(os.environ["SLURM_PROCID"])
    for index in range(14):
        cmd = get(SHARED / f"in-{k}-{index}", 610)
        target = SHARED / f"out-{k}-{index}"
        try:
            assert cmd["host"] == HOSTS[k] and cmd["index"] == index
            kind = cmd["op"]
            if kind == "probe":
                try:
                    reply = dict(reading=probe(), ticket=cmd["ticket"])
                except PortUnavailable as exc:
                    reply = dict(failed_port=str(exc), ticket=cmd["ticket"])
            elif kind == "train":
                reply = train(k, cmd)
            elif kind == "end":
                reply = {}
            else:
                raise ValueError(kind)
            put(target, op=kind, index=index, host=HOSTS[k], **reply)
            if kind == "end":
                return
        except Exception:
            put(target, error=traceback.format_exc())
            raise
    raise RuntimeError("step command limit")


if __name__ == "__main__":
    worker()
