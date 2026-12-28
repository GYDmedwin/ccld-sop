"""Runs under slurmstepd. No workload schedule, CM, or controller callback."""

import json
import os
from pathlib import Path
import secrets
import sys
import time

from pair import get, joined, launch_new, spawn, wait
from neutral import atomic_json, identities


def record(folder, event, **fields):
    with (folder / "launcher.jsonl").open("a") as file:
        print(
            json.dumps(dict(event=event, mono=time.monotonic_ns(), **fields)), file=file
        )


def new_rows(stream):
    while True:
        at = stream.tell()
        line = stream.readline()
        if not line.endswith("\n"):
            stream.seek(at)
            return
        yield json.loads(line)


def resume(root, init, old, port, ticket, rank, saved):
    delivery = port.claim(ticket)
    record(root, "delivery", receipt=delivery)
    hosts = init["hosts"].copy()
    source = hosts[rank]
    hosts[rank] = delivery["new_host"]
    activation = dict(
        job=init["job"],
        attempt=init["attempt"],
        epoch=1,
        hosts=hosts,
        request=ticket,
        checkpoint=saved,
    )
    atomic_json(root / "retire.json", activation)
    retired = joined(root, old)
    assert retired[0]["step"] >= saved
    record(root, "retired", last=retired)
    new = launch_new(root, activation, init["updates"])
    try:
        proofs = wait(root / "next", new, "proof")
        for i, p in enumerate(proofs):
            assert all(
                p[k] == activation[k] for k in ("job", "attempt", "epoch", "request")
            )
            assert (p["host"], p["rank"], p["pid"], p["step"]) == (
                hosts[i],
                i,
                new[i].pid,
                saved + 1,
            )
        assert len({(p["state"], p["gradient"]) for p in proofs}) == 1
        record(root, "resumed", proofs=proofs)
        record(root, "verified", reply=port.ack(ticket, hosts[rank]))
        record(root, "release", node=source, kept=port.release(source, hosts))
        assert joined(root / "next", new)[0]["step"] == init["updates"]
    finally:
        stop(new)


def stop(procs):
    for p in procs:
        if p.poll() is None:
            p.terminate()
            p.wait(8)


def dispatch(root, init, arm, procs):
    from price import quote, beneficial, WINDOW
    from port import Port
    from contextlib import ExitStack

    # Slurm environment belongs to the training processes. The private controller's
    # existing allocation client handles nested RPCs with no inherited allocation.
    job = os.environ.pop("SLURM_JOB_ID")
    assert job == init["job"]
    os.environ.pop("SLURM_JOBID", None)
    port = Port(job, init["hosts"])
    updates = {0: {}, 1: {}}
    switch = {}
    ticket = rank = last = None
    deadline = time.monotonic() + 120
    with ExitStack() as handles:
        files = {}
        while time.monotonic() < deadline:
            for r in (0, 1):
                if procs[r].poll() not in (None, 0):
                    raise RuntimeError("unexpected training exit")
                for kind in ("worker", "transport"):
                    path = root / f"{kind}-{r}.jsonl"
                    if not path.exists():
                        continue
                    if path not in files:
                        files[path] = handles.enter_context(path.open())
                    for row in new_rows(files[path]):
                        assert row["worker_pid"] == procs[r].pid and row["rank"] == r
                        if row["event"] == "update":
                            assert row["step"] == len(updates[r]) + 1
                            updates[r][row["step"]] = row
                        if row["event"] in ("reconnected", "peer_eof"):
                            switch[r] = row
            common = min(map(len, updates.values()))
            if common == init["updates"]:
                if ticket:
                    port.cancel(ticket)
                    record(
                        root, "cancel", ticket=ticket, reason="finished", common=common
                    )
                joined(root, procs)
                return
            time.sleep(0.018)
            if len(switch) != 2:
                continue
            if rank is None:
                (rank,) = [r for r, x in switch.items() if x["local_shutdown"]]
                assert (
                    switch[0]["seq"] == switch[1]["seq"]
                    and switch[0]["digest"] == switch[1]["digest"]
                )
                profile = dict(
                    init["profile"],
                    repair_step=switch[rank]["seq"],
                    attempt=init["attempt"],
                )
                source = init["hosts"][rank]
                record(
                    root,
                    "repair",
                    source=source,
                    rank=rank,
                    step=profile["repair_step"],
                )
            if common < profile["repair_step"] + 2 * WINDOW:
                continue
            assert updates[0][common]["state"] == updates[1][common]["state"]
            saved = get(root / "saved.json") if (root / "saved.json").exists() else 0
            if saved > common:
                continue
            ready = (
                saved
                and (root / "checkpoints" / f"iter_{saved:07d}" / "model.pt").is_file()
            )
            stage = port.status(ticket) if ticket else None
            assert stage != "NO_CAPACITY", "unhandled offer expiry"
            due = (
                not last
                or (arm != "once" and saved != last[1])
                or (arm in ("rate", "revoke") and common - last[0] >= WINDOW)
            )
            if not due and stage != "OFFER":
                continue
            work = (
                quote(updates, common, saved, init["updates"], profile)
                if ready
                else None
            )
            worth = beneficial(work)
            if stage == "OFFER":
                record(
                    root,
                    "grant",
                    ticket=ticket,
                    common=common,
                    saved=saved,
                    worth=worth,
                )
                if not ready or (arm == "revoke" and not worth):
                    port.cancel(ticket)
                    record(root, "cancel", ticket=ticket, common=common, reason="grant")
                    ticket = None
                    last = (common, saved)
                    continue
                resume(root, init, procs, port, ticket, rank, saved)
                return
            last = (common, saved)
            if not worth:
                record(root, "unprofitable", ticket=ticket, common=common, saved=saved)
                if ticket and arm == "revoke":
                    port.cancel(ticket)
                    record(
                        root, "cancel", ticket=ticket, common=common, reason="queued"
                    )
                    ticket = None
                continue
            name = "revise" if ticket else "offer_price"
            ticket = ticket or secrets.token_hex(8)
            port.send(ticket, source, work)
            record(root, name, ticket=ticket, work=work, saved=saved, source=source)
    raise TimeoutError("training did not finish")


def main():
    root = Path.cwd() / "a"
    ident = identities()
    assert ident["job"].isdecimal() and ident["comm"].startswith("slurmstepd")
    assert os.environ["CCLD_LOOPBACK_ONLY"] == "1" and os.uname().nodename == "pilotfe"
    end = time.monotonic() + 15
    while not (root / "allocation.json").is_file():
        if time.monotonic() > end:
            raise TimeoutError("no allocation")
        time.sleep(0.01)
    init = get(root / "allocation.json")
    assert init["job"] == ident["job"]
    arm = sys.argv[1]
    atomic_json(
        root / "batch.json",
        dict(ident, arm=arm, nodes=os.environ["SLURM_JOB_NODELIST"]),
    )
    procs = spawn(root)
    try:
        if arm == "plain":
            assert joined(root, procs)[0]["step"] == init["updates"]
        else:
            assert arm in ("once", "save", "rate", "revoke")
            dispatch(root, init, arm, procs)
        record(root, "complete", identity=identities())
    finally:
        stop(procs)


if __name__ == "__main__":
    main()
