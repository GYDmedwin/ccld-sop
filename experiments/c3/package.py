"""Run site delivery, release review and the existing CPU training competition."""

import argparse
import shutil
from pathlib import Path
from experiments.c2.package import suite
from experiments.q31.package import change, package


def build(kit):
    suite(kit, repair=True)
    tests = kit / "tests"
    shutil.copyfile(Path(__file__).with_name("station.py"), tests / "station.py")
    path = tests / "workloads.py"
    path.write_text(
        path.read_text().split("        from cases import joint, matrix")[0]
        + """        from station import exercise
        exercise(cfg["scene"], run, complete, state, nodes)
"""
    )
    # Let the existing operator take ownership before submitting a repair.
    for indent, value in [(8, "inbox"), (16, "[notice]")]:
        record = 'emit(out / "received.json", ' + value + ")"
        change(
            tests / "cases.py",
            record,
            record
            + "\n"
            + " " * indent
            + 'until(lambda: (out / "accepted.json").exists(), 8)',
        )
    shell = kit / "cluster/isolated.sh"
    change(
        shell,
        "trials=(matrix calibrate joint)",
        "trials=(support matrix calibrate joint)",
    )
    change(
        shell,
        "    if [[ -f \"$w/ctld.log\" ]];then grep 'SOP_ASYNC'",
        """    if [[ -f "$w/ctld.log" ]];then grep 'SOP_SITE' "$w/ctld.log" >"$t/result/$id/site.log" || :;fi
    if [[ -f "$w/ctld.log" ]];then grep 'SOP_ASYNC'""",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    package(
        parser.parse_args().output,
        customize=build,
        next_ready=True,
        priority=True,
        dual=True,
        cover=True,
    )
