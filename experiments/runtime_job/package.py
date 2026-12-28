"""Reuse the archived mixed-parallel workload, with live step and device evidence."""

import hashlib
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

from experiments.q31.package import change, copy
from tools import prepare_cm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT.parent / "outputs"


def stage(kit):
    copy(ROOT / ".build/cluster_manager", kit / "hcu-training-reliability/cluster_manager")
    copy(ARCHIVE / "CCLD-Runtime/cc-runtime", kit / "cc-runtime")
    copy(ROOT / "adapters", kit / "adapters", "controller")
    copy(ROOT / "ccld_sop", kit / "ccld_sop")
    (kit / "tools").mkdir()
    for name in ("__init__.py", "replay_cm.py"):
        shutil.copyfile(ROOT / "tools" / name, kit / "tools" / name)
    for name in ("runner.py", "train.py", "step.sh"):
        shutil.copyfile(ARCHIVE / "CCLD-Megatron" / name, kit / name)
    for name in ("capture.py", "reuse.sh"):
        shutil.copyfile(HERE / name, kit / name)
    shutil.copyfile(ARCHIVE / "CCLD-Q1/experiment/env.sh", kit / "env.sh")
    with (kit / "env.sh").open("a") as f:
        print('\nexport PYTHONPATH="$d:$PYTHONPATH" INTERVAL_MONITOR=1', file=f)

    train = kit / "train.py"
    change(
        train,
        "import ctypes",
        """import ctypes
from adapters.hardware import gpu_address
from cluster_manager.runtime.step_receipt import report_step""",
    )
    change(
        train,
        '        "layout",\n        pid=os.getpid(),',
        """        "layout",
        pid=os.getpid(),
        instance=os.environ["CCLD_SOP_INSTANCE"],
        gpu_pci=gpu_address(device.index),""",
    )
    change(
        train,
        '        mark("update",',
        """        report_step(step, False, step * MICROBATCHES * 2)
        mark("update",""",
    )

    run = kit / "runner.py"
    text = run.read_text()
    start = text.index('    inbox = Inbox(root, "mixed")')
    end = text.index("    for i in range(8):", start)
    run.write_text(
        text[:start]
        + """    from capture import attach
    inbox, tick = attach(root, stack)

"""
        + text[end:]
    )
    change(
        run,
        '                "--world",',
        '                "--step-receipts",\n                "--world",',
    )
    change(
        run,
        "        CCLD_RUN=str(watcher),",
        """        CCLD_RUN=str(watcher),
        CCLD_SOP_Q2="plan",""",
    )
    change(
        kit / "step.sh",
        'source "$W/env.sh"',
        """source "$W/env.sh"
sha256sum -c inputs.sha256 --status
"$PY" -B -c 'import capture, adapters.runtime, adapters.hardware' """.rstrip(),
    )


def build(dest, peers=False, sensors=False):
    prepare_cm.main()
    with tempfile.TemporaryDirectory() as td:
        kit = Path(td)
        stage(kit)
        if sensors:
            (kit / "sensor-arms").touch()
        if peers or sensors:
            exp = kit / "experiments/runtime_job"
            exp.mkdir(parents=True)
            (exp.parent / "one_side").mkdir()
            shutil.copyfile(HERE.parent / "one_side/runner.py", exp.parent / "one_side/runner.py")
            for name in ("replay.py", "peers.py", "sensor_fixture.py"):
                shutil.copyfile(HERE / name, exp / name)
            shutil.copyfile(HERE / "peers.sh", kit / "step.sh")
            shutil.copyfile(ROOT / "results/runtime-events.json", kit / "runtime-events.json")
            for case in ("slow-dp5", "hang-tp5", "crash-pp2"):
                src = ARCHIVE / "CCLD-RuntimeJob/result" / case
                dest_case = kit / "result" / case
                for pat in (
                    "manifest.json",
                    "domain.json",
                    "train.log",
                    "batches.jsonl",
                    "worker-*.jsonl",
                    "steps/*.jsonl",
                    "observations/*.jsonl",
                    "events/*.jsonl",
                    "watch/watch.jsonl",
                ):
                    for p in src.glob(pat):
                        f = dest_case / p.relative_to(src)
                        f.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(p, f)
        (kit / "inputs.sha256").write_text(
            "".join(
                f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(kit)}\n"
                for p in sorted(kit.rglob("*"))
                if p.is_file()
            )
        )
        with tarfile.open(dest, "x:gz", format=tarfile.GNU_FORMAT) as out:
            for path in sorted(kit.iterdir()):
                out.add(path, arcname=path.name)


if __name__ == "__main__":
    build(Path(sys.argv[1]), peers="--peers" in sys.argv[2:], sensors="--sensors" in sys.argv[2:])
