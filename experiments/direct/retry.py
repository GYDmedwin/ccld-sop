"""One allocation, a two-rank training command, and at most one local retry."""

import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

ARMS = ("plain", "latest", "usable", "confirm")


def record(root, event, epoch, **fields):
    with (root / "retry.jsonl").open("a") as out:
        print(
            json.dumps(
                dict(event=event, mono=time.monotonic_ns(), epoch=epoch, **fields)
            ),
            file=out,
        )


def checkpoint(root, arm, latest):
    """The notification is an upper bound. Never choose an unpublished future save."""
    if type(latest) is not int or latest <= 0 or arm == "plain":
        return None
    if arm == "latest":
        return latest
    versions = []
    for f in (root / "checkpoints").glob("iter_*/model.pt"):
        suffix = f.parent.name[5:]
        if (
            suffix.isdecimal()
            and 0 < int(suffix) <= latest
            and f.parent.name == f"iter_{int(suffix):07d}"
            and f.is_file()
            and f.stat().st_size
        ):
            versions.append(int(suffix))
    return max(versions, default=None)


def confirms(proofs, activation, pids):
    """A first update belongs to this replacement group and agrees at both ranks."""
    try:
        if len(proofs) != 2 or len(set(pids)) != 2:
            return False
        for r, p in enumerate(proofs):
            if any(
                p[k] != activation[k] for k in ("job", "attempt", "epoch", "request")
            ):
                return False
            if (p["rank"], p["pid"], p["host"], p["step"]) != (
                r,
                pids[r],
                activation["hosts"][r],
                activation["checkpoint"] + 1,
            ):
                return False
        return all(
            proofs[0][k] and proofs[0][k] == proofs[1][k] for k in ("gradient", "state")
        )
    except (KeyError, TypeError, IndexError):
        return False


def reap(procs):
    """Limit cleanup to children of this command."""
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        try:
            p.wait(3)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(3)


def run_pair(root, arm, init, plan=None):
    from pair import get, joined, launch_new, spawn

    epoch = 0 if plan is None else plan["epoch"]
    folder = root if not epoch else root / "next"
    procs = spawn(root) if not epoch else launch_new(root, plan, init["updates"])
    pids = [p.pid for p in procs]
    end = time.monotonic() + 55
    declared = False
    reason = "worker_exit"
    try:
        if epoch:
            record(root, "spawned", epoch, checkpoint=plan["checkpoint"], pids=pids)
            if arm != "confirm":
                record(
                    root,
                    "declared",
                    epoch,
                    checkpoint=plan["checkpoint"],
                    basis="spawn",
                    proofs=[],
                )
                declared = True
        while time.monotonic() < end:
            codes = [p.poll() for p in procs]
            if epoch and not declared:
                paths = [folder / f"proof-{r}.json" for r in (0, 1)]
                if all(path.is_file() for path in paths):
                    proofs = [get(path) for path in paths]
                    if not confirms(proofs, plan, pids):
                        reason = "invalid_proof"
                        break
                    record(
                        root,
                        "declared",
                        epoch,
                        checkpoint=plan["checkpoint"],
                        basis="proof",
                        proofs=proofs,
                    )
                    declared = True
            if None not in codes:
                if any(codes):
                    break
                if epoch and not declared:
                    reason = "missing_proof"
                    break
                done = joined(folder, procs)
                if done[0]["step"] != init["updates"]:
                    reason = "short_run"
                    break
                record(
                    root,
                    "complete",
                    epoch,
                    step=done[0]["step"],
                    state=done[0]["state"],
                )
                return True
            time.sleep(0.01)
        else:
            reason = "timeout"
    finally:
        reap(procs)
    record(
        root,
        "failed",
        epoch,
        codes=[p.returncode for p in procs],
        pids=pids,
        reason=reason,
    )
    return False


def main(arm):
    from neutral import atomic_json, identities
    from pair import get

    root = Path.cwd() / "a"
    ident = identities()
    assert (
        arm in ARMS
        and ident["job"].isdecimal()
        and ident["comm"].startswith("slurmstepd")
    )
    assert os.environ["CCLD_LOOPBACK_ONLY"] == "1" and os.uname().nodename == "pilotfe"
    end = time.monotonic() + 15
    while not (root / "allocation.json").exists():
        if time.monotonic() >= end:
            raise TimeoutError("no allocation")
        time.sleep(0.01)
    init = get(root / "allocation.json")
    assert (
        init["job"] == ident["job"] and init["epoch"] == 0 and len(init["hosts"]) == 2
    )
    atomic_json(
        root / "batch.json",
        dict(ident, arm=arm, nodes=os.environ["SLURM_JOB_NODELIST"]),
    )
    if run_pair(root, arm, init):
        return 0
    if arm == "plain":
        return 20
    latest = get(root / "saved.json") if (root / "saved.json").is_file() else None
    saved = checkpoint(root, arm, latest)
    if saved is None:
        record(root, "unavailable", 0, latest=latest)
        return 21
    plan = dict(
        job=init["job"],
        attempt=init["attempt"],
        epoch=1,
        hosts=init["hosts"],
        checkpoint=saved,
        request=secrets.token_hex(8),
    )
    record(root, "restart", latest=latest, **plan)
    return 0 if run_pair(root, arm, init, plan) else 22


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
