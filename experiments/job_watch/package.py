"""Build the existing isolated Slurm pilot with one management-loss exercise."""

import argparse
import shutil
from pathlib import Path

from experiments.c3.package import build as install
from experiments.q31.package import change, package


def build(kit):
    install(kit)
    tests = kit / "tests"
    for name in ("supervisor.py", "managed.py"):
        shutil.copyfile(Path(__file__).with_name(name), tests / name)
    change(
        tests / "workloads.py",
        '        from station import exercise\n        exercise(cfg["scene"], run, complete, state, nodes)',
        "        from supervisor import exercise\n        exercise(complete, state)",
    )
    change(
        kit / "cluster/isolated.sh",
        "trials=(support matrix calibrate joint)",
        "trials=(watch)",
    )
    change(
        tests / "train.py",
        "    begin = clock()",
        """    while (root / "pause").exists():
        time.sleep(.02)
    time.sleep(.06)
    begin = clock()""",
    )
    # Keep the real CPU worker, optimizer, socket transport and observation threads.
    change(
        tests / "collect.py",
        '("a","b","e","a/next","e/next","a/next/next")',
        '("a","unused","uncertain","applied")',
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    package(
        parser.parse_args().output,
        customize=build,
        next_ready=True,
        priority=True,
        dual=True,
        cover=True,
    )
