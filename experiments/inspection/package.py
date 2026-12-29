"""Package only the private CPU experiment. Use the same two-rank Q3.2 workers."""

from pathlib import Path
import sys, shutil

from experiments.q31.package import package, change
from experiments.q32.package import extend


def build(kit):
    here = Path(__file__).parent
    extend(kit, ["before", "parallel", "queued", "delivered"])
    tests = kit / "tests"
    for name in ("incident.py", "site_review.py", "receiver.py"):
        shutil.copyfile(here / name, tests / name)
    change(
        tests / "manager.py",
        '        profile=init["profile"],',
        """        profile=init["profile"], dual=True,""",
    )
    change(
        tests / "manager.py",
        "    drive_pair(m, init, session)",
        """    from incident import instrument
    instrument(m.ctx.sop_planner, channel, init["order"], emit)
    drive_pair(m, init, session)""",
    )
    path = tests / "workloads.py"
    source = path.read_text().split("def normal(")[0]
    path.write_text(
        source
        + """
with ExitStack() as stack:
    base_work.stack = stack
    assert not e.run("squeue", "-h", "-o", "%i")
    if cfg["scene"] == "calibrate":
        calibrate()
    else:
        from site_review import run
        run(cfg["scene"], complete)
"""
    )


if __name__ == "__main__":
    package(
        Path(sys.argv[1]),
        customize=build,
        next_ready=True,
        priority=True,
        dual=True,
        cover=True,
    )
