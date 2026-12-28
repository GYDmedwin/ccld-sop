"""Split an archived Job input and its device reader across two idle hosts."""

from dataclasses import asdict
import json
import logging
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
import time

from .replay import (
    Site,
    create_inbox,
    gpu_fixture,
    inputs,
    lines,
    manager,
    read,
    read_training,
    tick,
)
from .sensor_fixture import SENSOR_ARMS, trial
from adapters.hardware import HostProbe
from adapters.probe_link import ProbeLink
from adapters.runtime_events import NodeRelay
from tools.replay_cm import append


def worker(src, root, peer, case, arm):
    node = NodeRelay(root, "mixed")
    if arm != "read_only":
        rank = (case["live"]["ranks"][0] + int(arm in ("other_gpu", "other_hot"))) % 8
        pci = lines(src / f"worker-{rank}.jsonl")[0]["gpu_pci"]
        if arm in SENSOR_ARMS:
            node.probe = trial(root / "sys", pci, arm)
        else:
            counter = gpu_fixture(root / "sys", pci)
            node.probe = HostProbe(root / "sys")
            counter.write_text("ue: 1\nce: 0\n")
    exits = []
    for f in (src / "events").glob("*.jsonl"):
        for e in lines(f):
            assert e["host"] == node.probe.host
            if e["kind"] == "process_start":
                node.observe(e)
            elif not e.get("planned"):
                exits.append(e)
    # The replay deliberately holds all replies until the first event was received.
    link = ProbeLink(node, peer, node)
    deadline = time.monotonic() + 15
    while not link.closed:
        link.poll()
        if time.monotonic() > deadline:
            raise TimeoutError("missing request stream end")
        time.sleep(0.005)
    for e in exits:
        node.observe(e)
    for f in (root / "hardware").glob("*.jsonl"):
        for row in lines(f):
            peer.sendall((json.dumps((str(f.relative_to(root)), row)) + "\n").encode())


def receiver(src, root, peer, case, arm):
    starts = [lines(p)[0] for p in (src / "events").glob("*.jsonl")]
    (host,) = {r["host"] for r in starts}
    assert socket.gethostname() != host
    create_inbox(root, read(src / "manifest.json"), read(src / "domain.json"))
    job = manager(root, Site([host], [host]))
    link = ProbeLink(job.ctx.sop_inbox, peer)
    for i, _ in enumerate(inputs(src, root, lines(src / "batches.jsonl"))):
        read_training(job.ctx.sop_inbox, job.event_bus)
        before = tick(job)[0]
        if i == case["batch_index"]:
            break
    (event,) = [
        e
        for e in job.ctx.sop_planner.runtime_updates
        if dict(asdict(e), event_id=None)
        == dict(case["live"], event_id=None, ranks=tuple(case["live"]["ranks"]), hardware=())
    ]
    link.poll()
    assert not link.buffer and not link.closed
    peer.shutdown(socket.SHUT_WR)
    paths = {f"hardware/{r['instance']}.jsonl" for r in starts}
    reports = []
    with peer.makefile("rb") as stream:
        for raw in stream:
            name, report = json.loads(raw)
            assert name in paths and name == f"hardware/{report['instance']}.jsonl"
            append(root / name, report)
            reports.append(report)
    assert reports and any(r["rank"] in event.ranks for r in reports)
    if arm == "read_only":
        assert all(
            r["coverage"] == dict.fromkeys(("gpu", "host", "rdma"), "observed") for r in reports
        )
    after = tick(job)[0]
    assert (before["action"], before["reason"]) == (after["action"], after["reason"])
    updates = [r for r in job.ctx.sop_planner.runtime_updates if r.event_id == event.event_id]
    expected = "gpu_ue" if arm == "matching_gpu" else SENSOR_ARMS.get(arm)
    if expected:
        (changed,) = updates
        assert changed.version == event.version + 1 and changed.symptom == event.symptom
        (finding,) = changed.hardware
        assert finding.kind == expected and finding.host == host
        assert (finding.since_ns is not None) == (
            expected in ("gpu_ue", "thermal_throttle", "power_throttle")
        )
        if arm == "prior_hot":
            assert finding.observed_ns < min(r["observed_ns"] for r in reports)
        assert finding.device == case["replay_only"]["matching_gpu"][0]["device"]
    else:
        assert not updates
    return dict(
        source=src.name,
        arm=arm,
        reader=host,
        job=socket.gethostname(),
        original=asdict(event),
        updates=[asdict(e) for e in updates],
        requests=len(lines(link.path)),
        replies=len(reports),
        first_sample_ns=min(r["observed_ns"] for r in reports),
        action=after["action"],
        reason=after["reason"],
    )


def main(shared, hosts):
    from experiments.one_side.runner import link

    logging.disable(logging.WARNING)
    rank = hosts.index(socket.gethostname())
    os.environ["MASTER_ADDR"] = socket.gethostbyname(hosts[0])
    os.environ["RDMA_PEER_IP"] = socket.gethostbyname(hosts[1])
    port = 22000 + (int(os.environ["SLURM_JOB_ID"]) + 37 * int(os.environ["SLURM_STEP_ID"])) % 8000
    for case in read(Path("runtime-events.json"))["cases"]:
        if "live" not in case:
            continue
        src = Path("result") / case["source"]
        arms = (
            ("read_only", *SENSOR_ARMS)
            if Path("sensor-arms").exists()
            else ("read_only", "matching_gpu", "other_gpu")
        )
        for arm in arms:
            port += 2
            os.environ["MASTER_PORT"] = str(port)
            with TemporaryDirectory() as folder, link(rank) as peer:
                peer.settimeout(20)
                args = src, Path(folder), peer, case, arm
                if socket.gethostname() == hosts[0]:
                    result = receiver(*args)
                    append(shared / "peers.jsonl", result)
                    print(src.name, arm, result["action"], len(result["updates"]), flush=True)
                else:
                    worker(*args)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("verification requires enabled assertions")
    main(Path(sys.argv[1]), sys.argv[2].split(","))
