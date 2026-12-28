"""Same native build, guard and workload. Only the surplus ordering changes."""

import argparse, shutil
from pathlib import Path
from experiments.q31.package import package, change
from experiments.q3_joint.package import extend as previous
from experiments.eta.config import ARMS

HERE = Path(__file__).resolve().parent


def extend(kit, order=ARMS):
    assert sorted(order) == sorted(ARMS)
    previous(kit)
    c = kit / "cluster"
    shutil.copyfile(HERE.parent / "e0/config.py", c / "base_e0.py")
    shutil.copyfile(HERE / "config.py", c / "config.py")
    change(
        c / "isolated.sh",
        "trials=(calibrate live)",
        "trials=(calibrate " + " ".join(order) + ")",
    )
    change(c / "reuse.sh", "timeout -k 8 418", "timeout -k 8 602")
    change(c / "reuse.sh", "--time=00:06:50", "--time=00:09:50")
    change(
        c / "inner.sh",
        "export SOP_WINDOW_MS=65000;",
        'export SOP_WINDOW_MS=65000; export SOP_NEXT_READY=0; if [[ "$3" == eta ]]; then export SOP_NEXT_READY=1; fi;',
    )
    change(
        kit / "tests/workloads.py",
        "if initial else 750",
        'if initial else cfg["return_ms"]',
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    order = ARMS[::-1] if args.reverse else ARMS
    package(args.path, customize=lambda p: extend(p, order), next_ready=True)
