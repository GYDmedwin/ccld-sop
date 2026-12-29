"""Schedule inputs and simulate site operators. The inspector runs independently."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
from types import SimpleNamespace

from base_work import e, emit, jobs, read, stamp, until, inv
from adapters.cm import Planner
from adapters.metastack import MetaStack

out = Path(os.environ["OUT"])
port = "port_error/sim_rdma0:1"
gpu = "device_missing/gpu3"


def observations():
    return [
        json.loads(s)
        for s in (out / "reviews.jsonl").read_text().splitlines(True)
        if s.endswith("\n")
    ]


@contextmanager
def watching(sensors):
    emit(Path("sensors.json"), sensors)
    proc = subprocess.Popen([sys.executable, "-B", "/ft/tests/inspector.py"])
    try:
        until(lambda: Path("watching").exists(), 10)
        yield
        assert proc.poll() is None
    finally:
        Path("stop-site").touch()
        assert proc.wait(timeout=12) == 0


def matrix(complete):
    """One terminating allocation, independent outcomes after its manager exits."""
    names = [f"v{i:04}" for i in range(1, 7)]
    a, b, c, d, f, g = names
    sensors = {n: dict(host="PASSED", devices={port: True}) for n in names}
    sensors[b]["devices"][gpu] = False
    sensors[c]["host"] = ""
    sensors[d]["devices"] = {"port_error/sim_rdma0:2": True}
    sensors[f]["devices"][port] = False
    sensors[g]["host"] = "BROKEN_FORMAT"
    emit(Path("window.json"), {})
    job = jobs["batch"] = e.reserve("train-batch", ",".join(names), len(names))
    # Use the normal manager-to-controller channel, including native owner verification.
    from cluster_manager.node_management.recovery_channel import RecoveryChannel

    client = SimpleNamespace(
        current_job_id=job, get_job_nodes=lambda **kw: (True, e.inspect(job)[1])
    )
    client.recovery_channel = lambda hosts: RecoveryChannel(client, hosts)
    port_api = MetaStack(client, names, secrets.token_hex(12), 0)
    planner = Planner.__new__(Planner)
    planner.manager = SimpleNamespace(slurm_mgr=client)
    planner.view = SimpleNamespace(
        instances={i: dict(host=n) for i, n in enumerate(names)}
    )
    planner.capacity = SimpleNamespace(port=port_api)
    planner.reviews = {}
    with watching(sensors):
        for n in names:
            for key in [port, gpu, port] if n == b else [port]:
                kind, device = key.split("/")
                obs = SimpleNamespace(
                    kind=kind, device=device, observed_ns=time.time_ns(), host=n
                )
                planner.review_devices([SimpleNamespace(hardware=[obs])])
        tickets = {n: v["ticket"] for n, v in planner.reviews.items()}
        assert len(set(tickets.values())) == len(names)
        assert all(
            v["status"] == "CHECKING" for v in planner.reviews.values()
        ), planner.reviews
        del planner
        e.run(
            "scontrol",
            "update",
            "NodeName=" + f,
            "State=DRAIN",
            "Reason=independent-maintenance",
        )
        stamp(
            "reported",
            tickets=tickets,
            held={n: inv.state(n)["Comment"] for n in names},
        )
        assert not observations()
        complete("batch")
        until(lambda: len(observations()) == len(names), 15)
        rows = observations()
        stamp("released", results={r["node"]: r["result"] for r in rows})
        assert {r["node"]: r["result"] for r in rows} == {
            a: "NORMAL",
            b: "QUARANTINED",
            c: "unknown",
            d: "unknown",
            f: "QUARANTINED",
            g: "unknown",
        }

        def admit(key, n):
            jobs[key] = e.reserve("train-" + key, n, 1)
            assert e.inspect(jobs[key])[1] == [n]
            stamp("admitted", node=n, job=jobs[key])
            complete(key)

        admit("healthy", a)
        for n in names[1:]:
            try:
                e.reserve("blocked-" + n, n, 1)
            except RuntimeError:
                assert not e.run("squeue", "-h", "-n", "blocked-" + n, "-o", "%i")
                stamp("denied", node=n)
            else:
                raise AssertionError("unverified admission")
        # No direct inspector invocation. The operator receives the site inbox.
        inbox = [read(p) for p in (out / "operator").glob("*.json")]
        assert {r["node"] for r in inbox} == set(names[1:])
        emit(out / "received.json", inbox)

        def recheck(n, i):
            prior = len(observations())
            emit(Path("sensors.json"), sensors)
            emit(Path(f"repair-{i}-{n}.json"), [n, tickets[n]])
            until(lambda: len(observations()) > prior, 10)
            result = observations()[-1]
            assert result["node"] == n and result["operator"]
            return result["result"]

        assert recheck(b, 0) == "QUARANTINED"
        assert inv.state(b)["State"] == "IDLE+DRAIN"
        stamp("repair_failed", node=b)
        for n in names[1:]:
            sensors[n] = dict(host="PASSED", devices={port: True, gpu: True})
            assert recheck(n, 1) == "NORMAL"
            row = inv.state(n)
            if n == f:
                assert (
                    row["Reason"] == "independent-maintenance"
                    and row["State"] == "IDLE+DRAIN"
                )
                stamp("maintenance_held", node=n, reason=row["Reason"])
                continue
            if n == b:
                # Only the simulated operator clears the matching test drain.
                assert (
                    row["Reason"] == "sop-" + tickets[n]
                    and row["State"] == "IDLE+DRAIN"
                )
                e.run("scontrol", "update", "NodeName=" + n, "State=UNDRAIN")
                until(lambda: inv.inspect(n))
            admit("again-" + n, n)
        until(lambda: not e.run("squeue", "-h", "-o", "%i"))
        stamp("closed", statuses={n: inv.state(n)["State"] for n in names})


def joint(run, complete, state, nodes, repair):
    sensors = {n: dict(host="PASSED", devices={port: not repair}) for n in nodes()}
    sent = set()

    def consume():
        rows = observations()
        for item in rows:
            if not repair or item["result"] == "READY" or item["result"] in sent:
                continue
            name, ticket = item["node"], item["ticket"]
            row = inv.state(name)
            assert row["Reason"] == "sop-" + ticket and row["State"] == "IDLE+DRAIN"
            if item["result"] == "QUARANTINED":
                notice = read(out / "operator" / f"{name}-{ticket}-QUARANTINED.json")
                assert notice["action"] == "inspect_device" and notice["drained"]
                emit(out / "received.json", [notice])
                sensors[name]["devices"][port] = True
                emit(Path("sensors.json"), sensors)
                emit(Path("repair-1.json"), [name, ticket])
                stamp("repair_requested", node=name, ticket=ticket)
            else:
                assert item["operator"] and item["result"] == "SUSPECT"
                assert row["Comment"].startswith("SOP2/SUSPECT/0/" + ticket)
                # Operator clears only their own restriction after the site retest.
                e.run("scontrol", "update", "NodeName=" + name, "State=UNDRAIN")
                stamp("released_drain", node=name, ticket=ticket)
            sent.add(item["result"])
        return [r for r in rows if r["result"] == "READY"]

    with watching(sensors):
        run(complete, state, nodes, consume)
