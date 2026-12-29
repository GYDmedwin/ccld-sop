"""CPU tensor-parallel training with a controlled loss of one logical device.

The real manager chooses the target. The site and cost estimates are fixtures.
Each output row is a portable model/AdamW slice for this small deterministic job.
Run in an unused directory with python -m experiments.job_cycle.elastic DIR.
"""

from contextlib import closing
from datetime import timedelta
from functools import partial
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ccld_sop.elastic import Partition, Snapshot

ROWS, BATCH, SAVE, END = 12, 8, 2, 6
SLOTS = (("a", "0"), ("a", "1"), ("b", "0"), ("b", "1"))
FAILED = 2
MOMENTS = ("exp_avg", "exp_avg_sq")


def digest(parts):
    return sha256(b"".join(parts)).hexdigest()


def row_id(data):
    return digest(
        data[k].contiguous().numpy().tobytes() for k in ("weight", *MOMENTS, "step")
    )


def shard_id(rows):
    return digest(bytes.fromhex(v) for v in rows)


def groups(n):
    return (("TP", tuple(range(n))),) + tuple(("DP", (r,)) for r in range(n))


def model(start, width, saved=None):
    import torch

    w = torch.arange(start * 4, (start + width) * 4, dtype=torch.float64).reshape(
        width, 4
    )
    param = torch.nn.Parameter(w / 100)
    opt = torch.optim.AdamW([param], lr=0.01, foreach=False)
    if saved:
        param.data.copy_(torch.stack([s["weight"] for s in saved]))
        opt.state[param] = {k: torch.stack([s[k] for s in saved]) for k in MOMENTS}
        opt.state[param]["step"] = saved[0]["step"].clone()
    return param, opt


def slices(param, opt):
    state = opt.state[param]
    return [
        dict(
            weight=w.detach().clone(),
            step=state["step"].clone(),
            **{k: state[k][i].clone() for k in MOMENTS},
        )
        for i, w in enumerate(param)
    ]


def update(param, opt, cursor, rank=0, world=1):
    import torch
    import torch.distributed as dist

    indices = torch.arange(cursor, cursor + BATCH)
    x = ((indices[:, None] + torch.arange(4)) % 11).double() / 11
    opt.zero_grad()
    local = (x[:, None, :] * param).sum(-1)
    logits = [torch.empty_like(local) for _ in range(world)]
    if world > 1:
        dist.all_gather(logits, local.detach())
    logits[rank] = local  # backpropagate through the local classifier rows
    loss = torch.nn.functional.cross_entropy(torch.cat(logits, 1), indices % ROWS)
    loss.backward()
    opt.step()
    return loss.item()


def worker(folder, rank):
    import torch
    import torch.distributed as dist
    from tools import replay_cm as r

    a = r.read(folder / "command.json")
    reference = a.get("reference", False)
    world = len(a["hosts"])
    width = ROWS // world
    assert width * world == ROWS
    ids = range(rank * width, (rank + 1) * width)
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(folder / "store").as_uri(),
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=35),
    )
    step = a["checkpoint"]
    epoch = a["epoch"]
    ident = f"worker-{epoch}-{rank}"
    meta = dict(
        rank=rank,
        pid=os.getpid(),
        instance=ident,
        epoch=epoch,
        attempt=a["attempt"],
        host=a["hosts"][rank],
        device=a["devices"][rank],
    )
    r.append(folder / f"events/{ident}.jsonl", dict(meta, kind="process_start"))
    ckpt = Path(a["checkpoint_dir"]) / f"iter_{(step or SAVE):07d}"
    saved = None
    if step:
        assert (
            sha256((ckpt / "index.json").read_bytes()).hexdigest()
            == a["partition"]["checkpoint_id"]
        )
        assert a["partition"]["global_batch"] == BATCH
        saved = [
            torch.load(ckpt / f"{i}.pt", map_location="cpu", weights_only=True)
            for i in ids
        ]
        assert all(s["step"].item() == step for s in saved)
    w, opt = model(ids.start, width, saved)
    cursor = a["partition"]["consumed_samples"] if step else 0
    loaded = shard_id(map(row_id, slices(w, opt))) if step else None
    losses = []
    for it in range(step + 1, (END if step or reference else SAVE + 1) + 1):
        losses.append(update(w, opt, cursor, rank, world))
        cursor += BATCH
        if it == SAVE and not reference:
            ckpt.mkdir(parents=True, exist_ok=True)
            for i, rec in zip(ids, slices(w, opt)):
                torch.save(rec, ckpt / f"{i}.pt")
            dist.barrier()
            if rank == 0:
                r.put(
                    ckpt / "index.json",
                    dict(
                        step=it,
                        consumed=cursor,
                        rows=[
                            row_id(torch.load(ckpt / f"{i}.pt", weights_only=True))
                            for i in range(ROWS)
                        ],
                    ),
                )
        r.append(
            folder / f"steps/{ident}.jsonl",
            dict(
                meta,
                kind="step_end",
                iteration=it,
                consumed_samples=cursor,
                skipped=False,
            ),
        )
    dist.barrier()
    dist.destroy_process_group()
    if step or reference:
        torch.save(slices(w, opt), folder / f"final-{rank}.pt")
    result = dict(
        **meta,
        request=a["request"],
        loaded=loaded,
        losses=losses,
        final=list(map(row_id, slices(w, opt))),
    )
    tmp = folder / f".rank{rank}"
    r.put(tmp, result)
    tmp.replace(folder / f"rank{rank}.json")
    if not epoch and not reference:
        if rank == FAILED:
            sys.exit(9)  # a supervised process exit, no device is modified
        deadline = time.monotonic() + 90
        while not (folder / "retire").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("missing retirement")
            time.sleep(0.025)


def read_capabilities(binding, base, step, *, last_budget):
    """Fixture for the backend's preflight and supported partition catalogue."""
    import torch

    directory = base / f"iter_{step:07d}"
    index = (directory / "index.json").read_bytes()
    state = json.loads(index)
    rows = state["rows"]
    if (
        len(rows) != ROWS
        or state["step"] != step
        or any(
            row_id(torch.load(directory / f"{i}.pt", weights_only=True)) != v
            for i, v in enumerate(rows)
        )
    ):
        raise ValueError("incomplete checkpoint")
    # Controlled per-device eligibility and costs. No action is chosen here.
    usable = {slot: (0 if i == FAILED else 4096) for i, slot in enumerate(SLOTS)}
    usable[SLOTS[-1]] = last_budget
    profiles = []
    # Exhaustive only for this four-slot fixture. Offer ALL placements,
    # including incompatible ones, independent of the failed device.
    for n, load_s, step_s in ((2, 0.1, 0.4), (3, 0.2, 0.25), (4, 0.1, 0.15)):
        width = ROWS // n
        expected = tuple(shard_id(rows[i : i + width]) for i in range(0, ROWS, width))
        profiles.extend(
            Partition(
                f"tp{n}", slots, groups(n), (width * 512,) * n, load_s, step_s, expected
            )
            for slots in combinations(SLOTS, n)
        )
    return Snapshot(
        **binding,
        step=step,
        checkpoint_id=sha256(index).hexdigest(),
        consumed_samples=state["consumed"],
        global_batch=BATCH,
        goal_step=END,
        usable_bytes=usable,
        profiles=tuple(profiles),
    )


def run(folder, last_budget):
    import torch
    from tools import replay_cm as r
    from adapters.coordination import Coordination
    from experiments.job_cycle.local import checkpoint

    torch.set_num_threads(1)
    folder.mkdir(parents=True)
    base = folder / "save"
    hosts = ["a", "b"]
    site = r.Site(hosts, hosts, hosts)
    children = []

    class Port:
        def reconcile(self, req, allocation):
            assert (
                set(allocation) == set(site.assigned)
                and req.attempt == "local"
                and req.epoch == 0
            )
            return dict(JobState="RUNNING")

    def train(path, action):
        path.mkdir()
        n = len(action["hosts"])
        spec = action.get("partition", {})
        g = spec.get("groups", groups(n))
        meta = dict(
            job="train",
            attempt=action["attempt"],
            epoch=action["epoch"],
            checkpoint=str(base),
            step_receipts=True,
        )
        if action["epoch"]:
            meta["resume_step"] = action["checkpoint"]
        r.create_inbox(
            path,
            meta,
            dict(world_size=n, groups=[dict(axis=k, ranks=list(rs)) for k, rs in g]),
        )
        r.put(path / "command.json", action)
        m = r.manager(path, site)
        processes = []
        for rank in range(n):
            with (path / f"worker-{rank}.log").open("w") as log:
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        "experiments.job_cycle.elastic",
                        str(path),
                        str(rank),
                    ],
                    env=dict(
                        os.environ,
                        OMP_NUM_THREADS="1",
                        OPENBLAS_NUM_THREADS="1",
                        GLOO_SOCKET_IFNAME="lo0" if sys.platform == "darwin" else "lo",
                    ),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            processes.append(proc)
            children.append(proc)
        deadline = time.monotonic() + 75
        for i, proc in enumerate(processes):
            while not (path / f"rank{i}.json").exists():
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"missing worker result: {path}/worker-{i}.log")
                time.sleep(0.025)
        records = [r.read(path / f"rank{i}.json") for i in range(n)]
        assert all(
            rec["pid"] == proc.pid and rec["request"] == action["request"]
            for proc, rec in zip(processes, records)
        )
        if not action.get("reference"):
            checkpoint(
                m,
                "loaded" if action["epoch"] else "saved",
                action["checkpoint"] or SAVE,
            )
        r.tick(m)
        return m, processes, records

    try:
        original = dict(
            request="old",
            attempt="local",
            epoch=0,
            hosts=[h for h, _ in SLOTS],
            devices=[d for _, d in SLOTS],
            checkpoint=0,
            checkpoint_dir=str(base),
        )
        _, control, baseline = train(
            folder / "reference", dict(original, reference=True)
        )
        assert all(proc.wait(timeout=15) == 0 for proc in control)
        old, procs, records = train(folder / "old", original)
        assert procs[FAILED].wait(timeout=10) == 9
        p = old.ctx.sop_planner

        def retire(cmd):
            assert tuple(zip(cmd["hosts"], cmd["devices"])) == SLOTS
            assert "partition" not in cmd
            assert set(cmd["old_instances"]) == {r["instance"] for r in records}
            (folder / "old" / "retire").touch()
            assert all(
                proc.wait(timeout=15) == (9 if i == FAILED else 0)
                for i, proc in enumerate(procs)
            )
            return [x["instance"] for x in records]

        def launch(cmd):
            new, workers, proof = train(folder / "new", cmd)
            assert all(w.wait(timeout=15) == 0 for w in workers)
            return (
                cmd["request"],
                new.ctx.sop_inbox,
                {i: v["loaded"] for i, v in enumerate(proof)},
            )

        with closing(Coordination(p, Port(), "7", budget_ms=1000)) as s:
            reader = partial(read_capabilities, last_budget=last_budget)
            s.bind_checkpoint(retire, launch, elastic=reader)
            s.enable_execution()
            row = records[FAILED]
            r.append(
                folder / "old" / "events" / (row["instance"] + ".jsonl"),
                dict(row, kind="process_exit", code=procs[FAILED].returncode),
            )
            plan, _ = r.tick(old)
            assert s.proof and not s.need and not s.hold
            proof = s.proof

        final = [
            r.read(folder / "new" / f"rank{i}.json") for i in range(len(plan["target"]))
        ]
        reference = baseline[0]["losses"]
        assert all(x["losses"] == reference for x in baseline)
        assert all(x["losses"] == reference[: SAVE + 1] for x in records)
        assert all(x["losses"] == reference[SAVE:] for x in final)

        # Lossless transfer is checked by the Job before acknowledging the
        # restart. Later floating-point reductions can depend on shard shape.
        def state(group, n):
            return [
                x
                for i in range(n)
                for x in torch.load(folder / group / f"final-{i}.pt", weights_only=True)
            ]

        before, after = state("reference", len(baseline)), state("new", len(final))
        assert len(before) == len(after) == ROWS
        errors = {
            key: max(
                (x[key] - y[key]).abs().max().item() for x, y in zip(before, after)
            )
            for key in before[0]
        }
        assert errors["step"] == 0
        for x, y in zip(before, after):
            for key in x:
                torch.testing.assert_close(x[key], y[key], rtol=0, atol=1e-14)
        result = dict(
            logical_unavailable=SLOTS[FAILED],
            logical_last_budget_bytes=last_budget,
            action=plan["action"],
            layout=plan["partition"]["name"],
            devices=list(zip(plan["target"], plan["partition"]["devices"])),
            proof=proof,
            losses=reference,
            control_width=len(baseline),
            checkpoint_load_exact=proof["digests_checked"],
            losses_exact=True,
            final_max_abs_error=errors,
            final_matches_atol=1e-14,
            final_bytes_exact=all(
                row_id(x) == row_id(y) for x, y in zip(before, after)
            ),
        )
        r.put(folder / "result.json", result)
        print(json.dumps(result, indent=2))
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.wait()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("rank", nargs="?", type=int, help=argparse.SUPPRESS)
    parser.add_argument(
        "--last-budget", type=int, default=4096, help="simulated byte budget for b:1"
    )
    args = parser.parse_args()
    path = args.folder.resolve()
    if args.rank is not None:
        worker(path, args.rank)
    else:
        run(path, args.last_budget)
