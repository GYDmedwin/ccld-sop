"""Re-use the four-job, CPU-only private FrontEnd cluster for release review."""

import shutil
from pathlib import Path
from experiments.q31.package import change, package


def install(kit):
    tests = kit / "tests"
    for name in ("cases.py", "inspector.py"):
        shutil.copyfile(Path(__file__).with_name(name), tests / name)
    change(
        tests / "workloads.py",
        "        run(complete, state, nodes)",
        """        from cases import joint, matrix
        if cfg["scene"]=="matrix":
            matrix(complete)
        else:
            joint(run,complete,state,nodes,repair=False)""",
    )


def suite(kit, repair=False):
    from experiments.c1.package import build

    build(kit)
    if repair:
        change(kit / "tests/workloads.py", "repair=False", "repair=True")
    change(
        kit / "cluster/isolated.sh",
        "trials=(calibrate joint)",
        "trials=(matrix calibrate joint)",
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repair", action="store_true")
    args = parser.parse_args()
    package(
        args.output,
        customize=lambda kit: suite(kit, args.repair),
        next_ready=True,
        priority=True,
        dual=True,
        cover=True,
    )
