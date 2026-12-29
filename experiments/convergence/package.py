"""Run the overlapping partition case with a disposable private Slurm controller."""

import argparse
import json
from types import SimpleNamespace as NS
from pathlib import Path
import shutil

from experiments.late_evidence.package import build as continuity
from experiments.q31.package import change, package

HERE = Path(__file__).parent


def include_replays(kit):
    from .replay import ingest, r, recorded_quotes, source_for

    # Only the recorded inputs. No checkpoints, author notes or expected actions.
    for name in (
        "tools/__init__.py",
        "tools/replay_cm.py",
        "tools/replay_benefit.py",
        "experiments/one_side/boundary.py",
        "experiments/convergence/replay.py",
    ):
        (kit / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(HERE.parents[1] / name, kit / name)
    (kit / "windows.json").write_text(json.dumps(list(recorded_quotes())))
    for mode in ("boundary", "flight"):
        source = source_for(mode)
        dest = kit / mode
        dest.mkdir()
        meta = dict(r.read(source / "manifest.json"), checkpoint=None)
        r.create_inbox(dest, meta, r.read(source / "domain.json"))
        ingest(NS(ctx=NS(sop_inbox=NS(root=dest))), source, -1, 45)
        for file in (source / "events").glob("*.jsonl"):
            row = r.lines(file)[0]
            assert row["kind"] == "process_start"
            row["host"] = f"v{(7 if mode == 'flight' else 9) + row['rank']//8:04d}"
            r.append(dest / "events" / file.name, row)


def build(kit):
    continuity(kit)
    include_replays(kit)
    cluster, tests = kit / "cluster", kit / "tests"
    change(cluster / "isolated.sh", "trials=(watch)", "trials=(overlap)")
    change(
        cluster / "inner.sh",
        "PartitionName=standard Nodes=ALL",
        "PartitionName=standard Nodes=v[0001-0005]",
    )
    change(
        cluster / "inner.sh", "SOP_NEXT_READY=2", "SOP_NEXT_READY=2 SOP_WINDOW_MS=65000"
    )
    change(cluster / "config.py", 'print(3, 0, "unified")', 'print(2, 1, "adaptive")')
    change(cluster / "expand.py", "'train-c':'standard'", "'train-risk':'standard'")
    src = (HERE.parent / "q32/workloads.py").read_text()
    ordinary = src[src.index("def normal(") : src.index("def ordinary_if_running(")]
    change(
        tests / "workloads.py",
        "with ExitStack() as stack:",
        ordinary + "\nwith ExitStack() as stack:",
    )
    change(
        tests / "workloads.py",
        "        exercise(complete, state, delayed)",
        "        from overlap import exercise_pool\n        exercise_pool(stack, normal, complete, state, snapshot)",
    )
    shutil.copyfile(HERE / "overlap.py", tests / "overlap.py")
    change(
        tests / "collect.py",
        '("a","holder","unused","uncertain","applied")',
        '("risk","b")',
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    package(
        cli.parse_args().output,
        customize=build,
        next_ready=True,
        priority=True,
        dual=True,
        cover=True,
    )
