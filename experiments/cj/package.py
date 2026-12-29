"""Private Cluster -> Job rechecks, plus the unmodified C3 regression scenes."""

import argparse
from pathlib import Path
import shutil

from experiments.c3.package import build as site
from experiments.q31.package import change, package


def build(kit):
    site(kit)
    tests = kit / "tests"
    shutil.copyfile(Path(__file__).with_name("feedback.py"), tests / "feedback.py")
    change(
        tests / "workloads.py",
        '        exercise(cfg["scene"], run, complete, state, nodes)',
        """        if cfg["scene"] == "feedback":
            from feedback import exercise_feedback
            exercise_feedback(complete, state, nodes)
        else:
            exercise(cfg["scene"], run, complete, state, nodes)""",
    )
    change(
        kit / "cluster/isolated.sh",
        "trials=(support matrix calibrate joint)",
        "trials=(feedback support matrix calibrate joint)",
    )
    # The previous pilot explicitly ended observation on the first HOLD.
    # Leave both processes alive within the original deadline for this trial.
    cm = tests / "cm_live.py"
    change(
        cm,
        "budget_ms=30000",
        'budget_ms=3000 if root.name=="h" and Path("feedback").exists() else 30000',
    )
    change(
        cm,
        "elif session.hold:",
        'elif session.hold and not (Path("feedback").exists() and session.hold.get("retained")):',
    )
    agent = kit / "runtime/agent.py"
    change(
        agent,
        "                h=get('hold.json')",
        """                try:
                    h=get('hold.json')
                except FileNotFoundError:
                    continue""",
    )
    change(
        agent,
        "                mark('held',request=",
        """                if Path('feedback').exists() and h.get('retained'):
                    if time.monotonic()>deadline:raise TimeoutError('site review')
                    time.sleep(.05)
                    continue
                mark('held',request=""",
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
