"""Run the pair driver on loopback with CPU workers and the private controller handlers.

Run once per fresh directory, from the repository root. The spare is a logical
label. Only the job manager can decide to ask for it and restart the workers.
"""

import argparse
from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import secrets
import sys
import tarfile
import time
from tempfile import TemporaryDirectory

from tools import replay_cm as r
from adapters.sharing import Sharing
from experiments.job_cycle.controller import controller
from experiments.q32.package import extend, package, change


@contextmanager
def staged_workers(folder):
    """Build the same two-rank worker kit once per isolated process."""
    with TemporaryDirectory() as temp:
        kit = Path(temp)
        archive = kit / "local.tgz"
        package(archive, customize=lambda d: extend(d, ["move"]))
        with tarfile.open(archive) as src:
            for name in (
                "tests/manager.py",
                "tests/pair.py",
                "tests/train.py",
                "tests/cm_live.py",
                "tests/tcp_health.py",
                "tests/transport.py",
                "cluster/expand.py",
                "cluster/inventory.py",
                "runtime/kernel.py",
            ):
                src.extract(name, kit, filter="data")
        # Only relocate the worker entry point and its Python interpreter.
        pair = kit / "tests/pair.py"
        change(pair, '"/ft/tests/train.py"', repr(str(kit / "tests/train.py")))
        change(pair, "sys.executable", repr(os.getenv("WORKER_PYTHON", sys.executable)))
        sys.path[:0] = [str(kit / "tests"), str(kit / "cluster")]
        os.environ.update(
            DEST=str(folder),
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            PYTHONPATH=os.pathsep.join(
                [
                    str(kit / "runtime"),
                    str(r.ROOT / ".build"),
                    str(r.ROOT),
                    os.getenv("WORKER_PATH", ""),
                ]
            ),
        )
        yield


def _lose_selected_save(manager, job, init, session, folder):
    """Withdraw only the private checkpoint after both original writers exit."""
    from unittest.mock import patch

    joined = manager.joined

    def after_exit(path, procs):
        stopped = joined(path, procs)
        command = r.read(folder / "retire.json")
        assert path == folder and all(
            row["retired_by"] == command["request"] for row in stopped
        )
        saved = folder / "checkpoints" / f"iter_{command['checkpoint']:07d}"
        (saved / "model.pt").rename(folder / "withheld.pt")
        return stopped

    with patch.object(manager, "joined", after_exit):
        try:
            manager.drive_pair(job, init, session)
        except ValueError as exc:
            if str(exc) != "checkpoint disappeared during retirement":
                raise
        else:
            raise AssertionError("handover did not stop on lost checkpoint")


def _delay_delivery(port, planner, until):
    # Delay only the existing receipt. The site has already assigned the host.
    # Nothing here chooses a plan, cancels a claim or stops a worker.
    native = port.readback

    def delayed():
        receipt = native()
        if not receipt or receipt["status"] != "DELIVERED":
            return receipt
        start = planner.updated
        deadline = time.monotonic() + 35
        while planner.updated < until:
            if time.monotonic() > deadline:
                raise TimeoutError("no progress while awaiting reply")
            time.sleep(0.002)
        r.put(
            planner.root / "delayed.json",
            dict(request=receipt["request"], delivered=start, observed=planner.updated),
        )
        return receipt

    port.async_readback = True
    port.readback = delayed


def run(folder, delay_ms, protect=False, lose_checkpoint=False, late_reply=False):
    source = r.OUTPUT / "CCLD-Equal/live/result/both-D-1/a"
    init = dict(
        r.read(source / "allocation.json"),
        attempt=secrets.token_hex(12),
        updates=160,
        delay_ms=delay_ms,
        reroute=True,
    )
    hosts = init["hosts"]
    spare = "v0003"
    folder.mkdir(parents=True)
    r.create_inbox(
        folder,
        dict(
            r.read(source / "manifest.json"),
            attempt=init["attempt"],
            checkpoint=str(folder / "checkpoints"),
        ),
        r.read(source / "domain.json"),
    )
    r.put(folder / "allocation.json", init)
    r.put(folder / "window.json", {})
    site = r.Site(hosts, hosts, [*hosts, spare])
    job = r.manager(folder, site)

    def applied(target):
        assert sorted(target) == sorted(site.assigned)
        site.active = target

    site.reconcile = applied
    with staged_workers(folder), controller(folder, site, init, protect=protect) as (
        api,
        port,
    ):
        import manager

        api.exchange("inspect")
        session = Sharing(
            job.ctx.sop_planner,
            port,
            init["job"],
            profile=init["profile"],
            budget_ms=init["budget_ms"],
        )
        if late_reply:
            _delay_delivery(port, job.ctx.sop_planner, 140)
        if lose_checkpoint:
            _lose_selected_save(manager, job, init, session, folder)
        else:
            manager.drive_pair(job, init, session)
        if session.proof:
            assert api.exchange("read")["notes"][1].startswith("SOP2/SUSPECT/")
            assert api.exchange("reinspect2")["notes"][1].startswith("SOP2/READY/")
        if late_reply:
            delay = r.read(folder / "delayed.json")
            assert delay["delivered"] < 140 <= delay["observed"]
            assert not session.proof and not session.assistance.last
            assert site.assigned == list(hosts)
            assert api.exchange("read")["notes"][2].startswith("SOP2/SUSPECT/")
            assert api.exchange("reinspect3")["notes"][2].startswith("SOP2/READY/")
        native = api.exchange("read")
        assert not session.reports.pending and native["notifications"] >= 1
        assert not session.assistance.pending
        assert sum(x["command"].startswith("ACK2:") for x in api.events) == int(
            bool(session.proof)
        )
        assert not (protect and session.proof)
    events = r.lines(session.log)
    if lose_checkpoint:
        assert events[-1]["event"] == "escalated" and session.hold
        assert not session.proof and not (folder / "next").exists()
        assert session.reports.last.result == "unconfirmed"
        assert session.assistance.last.state == "open"
        assert session.hold["request"] == session.assistance.last.request
        assert session.hold["request"] == session.reports.last.operation
        assert native["mailbox"].startswith(
            "DELIVERED:" + session.hold["request"] + ":"
        )
        assert "Progress is unconfirmed" in native["notice"]
        assert len(site.assigned) == 3
    else:
        assert (
            events[-1]["event"] == "complete" and events[-1]["step"] == init["updates"]
        )
    if session.proof:
        command = r.read(folder / "retire.json")
        for rank in range(2):
            old = r.read(folder / f"done-{rank}.json")
            new = r.read(folder / "next" / f"proof-{rank}.json")
            assert old["pid"] != new["pid"] and new["step"] == command["checkpoint"] + 1
            assert new["request"] == command["request"]
            saved = next(
                row
                for row in r.lines(folder / f"worker-{rank}.jsonl")
                if row.get("step") == command["checkpoint"]
            )
            loaded = r.lines(folder / "next" / f"worker-{rank}.jsonl")[0]
            assert loaded["event"] == "restored" and saved["state"] == loaded["state"]
    elif not lose_checkpoint:
        assert not (folder / "retire.json").exists() and not session.hold
    assert job.ctx.sop_planner.last_health["transport"] == "frames_repaired"
    done = r.read((folder / "next" if session.proof else folder) / "done-0.json")
    assert (done["step"] == init["updates"]) != lose_checkpoint
    result = dict(
        delay_ms=delay_ms,
        protect=protect,
        proof=session.proof,
        events=[x["event"] for x in events],
        final=done["step"] if not lose_checkpoint else None,
        state=done["state"],
        allocation=site.assigned,
        mailbox=native["mailbox"],
        notifications=native["notifications"],
    )
    r.put(folder / "verification.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--delay-ms", type=int, default=112)
    cli.add_argument("--lose-checkpoint", action="store_true")
    cli.add_argument("--late-reply", action="store_true")
    cli.add_argument(
        "--protect", action="store_true", help="register a peer unable to shrink"
    )
    args = cli.parse_args()
    logging.disable(logging.INFO)
    run(
        args.folder.resolve(),
        args.delay_ms,
        args.protect,
        args.lose_checkpoint,
        args.late_reply,
    )
