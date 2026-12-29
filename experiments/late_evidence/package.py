"""Use the same Job-loss kit with both receipt paths unavailable and late hardware input."""

import argparse
from pathlib import Path
import shutil
from experiments.job_watch.package import build as install
from experiments.q31.package import change, package


def build(kit):
    install(kit)
    tests = kit / "tests"
    shutil.copyfile(Path(__file__).with_name("delayed.py"), tests / "delayed.py")
    change(
        tests / "workloads.py",
        "        exercise(complete, state)",
        "        import delayed\n        exercise(complete, state, delayed)",
    )
    change(
        tests / "collect.py",
        '("a","unused","uncertain","applied")',
        '("a","holder","unused","uncertain","applied")',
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
