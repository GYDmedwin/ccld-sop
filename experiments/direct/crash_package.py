"""Counterbalanced crash controls on private native sbatch jobs."""

from pathlib import Path
import shutil
import subprocess
import sys

from experiments.direct.package import HERE, study
from experiments.equal.package import cut
from experiments.q31.package import change, package

SCENES = ("good", "missing", "early")
ARMS = ("plain", "latest", "usable", "confirm")


def lane(i):
    # Three waves per block. Each wave runs the four arms concurrently.
    return [
        f"{SCENES[k]}-{ARMS[(i+k+offset)%4]}-{block}"
        for block, order, offset in ((1, range(3), 0), (2, reversed(range(3)), 2))
        for k in order
    ]


def extend(kit):
    study(kit)
    tests = kit / "tests"
    cluster = kit / "cluster"
    shutil.copyfile(HERE / "crash_driver.py", tests / "workloads.py")
    shutil.copyfile(HERE / "retry.py", tests / "retry.py")
    (cluster / "config.py").write_text(
        f"""import json, sys
from pathlib import Path
scene, arm, rep = sys.argv[1].split("-")
assert scene in {SCENES!r} and arm in {ARMS!r} and rep in ("1", "2")
Path(sys.argv[2]).write_text(json.dumps(dict(scene=scene, arm=arm, block=int(rep)), indent=2))
"""
    )
    train = tests / "train.py"
    change(
        train,
        'epoch = init["epoch"]',
        """import os
from pathlib import Path
# Only the worker fixture consumes the fault schedule.
scene = json.loads((Path(os.environ["OUT"]) / "provision.json").read_text())["scene"]
epoch = init["epoch"]""",
    )
    change(
        train,
        'wait(root / "window.json")',
        """wait(root / "window.json")
if epoch and rank == 1 and scene == "early":
    wait(root / "ready-0.json")
    log("worker", "injected_exit", mono=clock(), code=48, step=start)
    os._exit(48)""",
    )
    change(
        train,
        'publish = not (init.get("withhold") and 72 < i < 168)',
        'publish = not (scene == "missing" and i == 16)',
    )
    change(
        train,
        'atomic_json(root / ("saved.json" if publish else "unpublished.json"), i)',
        """log("worker", "save_notice", mono=clock(), step=i, location=directory.parent.name)
        atomic_json(root / "saved.json", i)""",
    )
    # Wait until rank 1 received rank 0's step-complete marker. Rank 0
    # enters receive on the next iteration and observes the actual EOF.
    change(
        train,
        "    if stop:\n        break",
        """    if not epoch and rank == 1 and i == 19:
        log("worker", "injected_exit", mono=clock(), code=47, step=i)
        os._exit(47)
    if stop:
        break""",
    )
    iso = cluster / "isolated.sh"
    change(iso, 'run_case calibrate "${groups[0]}"\n', "")
    cut(
        iso,
        'lane "${groups[0]}"',
        "rc=0\nfor pid in",
        "".join(
            'lane "${groups[' + str(i) + ']}" ' + " ".join(lane(i)) + " & pids+=($!)\n"
            for i in range(4)
        ),
    )
    inner = cluster / "inner.sh"
    change(
        inner,
        "python3 -B -u /ft/tests/collect.py",
        """python3 -B -u /ft/tests/collect.py
for dir in a a/next;do
    [[ -d "$dir" ]] || continue
    for f in "$dir"/process-*.log;do
        if [[ -f "$f" ]];then tail -20 "$f" >"$OUT/$f";fi
    done
done""",
    )
    for path in (inner, iso):
        subprocess.run(["bash", "-n", str(path)], check=True)
    for path in [*tests.glob("*.py"), cluster / "config.py"]:
        compile(path.read_text(), str(path), "exec")


if __name__ == "__main__":
    package(
        Path(sys.argv[1]),
        customize=extend,
        next_ready=True,
        priority=True,
        dual=True,
        cover=True,
    )
