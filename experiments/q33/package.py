"""Re-use the Q3.2 lab, supervisors, CPU training, health and queue clients."""

import shutil, sys
from pathlib import Path
from experiments.q31.package import package, change
from experiments.q32.package import extend as q32

here = Path(__file__).resolve().parent
cases = ["dedicated", "public", "mixed", "lend", "burst"]


def extend(kit, scenes):
    q32(kit, scenes)
    test = kit / "tests"
    base, _ = (test / "workloads.py").read_text().split("def trial(stack):")
    (test / "lab.py").write_text(base)
    (test / "manager.py").rename(test / "pair_driver.py")
    shutil.copyfile(here / "workloads.py", test / "workloads.py")
    shutil.copyfile(here / "manager.py", test / "manager.py")
    shutil.copyfile(here / "config.py", kit / "cluster/config.py")
    if "burst-r" in scenes:
        # A consumes the common cover first. Only the injected times change.
        change(
            kit / "cluster/config.py",
            "Path(sys.argv[2]).write_text",
            'if name == "burst-r":\n    cfg["faults"] = dict(a=8100, c=10400)\n'
            "Path(sys.argv[2]).write_text",
        )
    # Both A and C now use the same CCL-D + FTCCL DP path. Keep the TCP probe for calibration.
    change(
        test / "collect.py",
        'for key in ("a","b","d","a/next"):',
        """calibrating=not Path("c").exists()
for key in (("a","b","a/next") if calibrating else ("b","d")):""",
    )
    change(
        test / "collect.py",
        'for key in (["c"] if Path("c").exists() else []):',
        'for key in ([] if calibrating else ["a","c"]):',
    )


if __name__ == "__main__":
    names = sys.argv[2:] or cases
    assert all(n in cases or n in [k + "-r" for k in cases] for n in names) and len(
        set(names)
    ) == len(names)
    package(Path(sys.argv[1]), customize=lambda kit: extend(kit, names))
