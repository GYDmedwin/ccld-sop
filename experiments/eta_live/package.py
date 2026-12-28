"""Run the two native dispatch policies against matched gap and review workloads."""

import argparse
from pathlib import Path
import shutil

from experiments.eta.config import WAVES
from experiments.q31.package import ROOT, change, package as build
from experiments.q3_joint.package import extend as joint

# f/p controls checkpoint publication. l extends one review only. F/E selects the controller policy.
# The same four cells run in reverse order in the second block.
ORDERS = {
    1: ("fF1", "pE1", "fE1", "pF1"),
    2: ("pF2", "fE2", "pE2", "fF2"),
    3: ("fF3", "lE3", "fE3", "lF3"),
    4: ("lF4", "fE4", "lE4", "fF4"),
}


def extend(kit, block):
    # Each cell gets a fresh controller. Do not include the joint harness's
    # test-only LAB_FREE hook for resetting a running controller between waves.
    native = kit / "metastack/ccld_async.inc"
    original = native.read_bytes()
    joint(kit)
    native.write_bytes(original)
    cluster, tests = kit / "cluster", kit / "tests"
    order = ORDERS[block]
    change(
        cluster / "isolated.sh",
        "trials=(calibrate live)",
        "trials=(calibrate " + " ".join(order) + ")",
    )
    change(cluster / "reuse.sh", "timeout -k 8 418", "timeout -k 8 602")
    change(cluster / "reuse.sh", "--time=00:06:50", "--time=00:09:50")
    inner = cluster / "inner.sh"
    change(inner, "waves=(w0 w1 w2 w3)", "waves=(w0)")
    change(
        inner,
        "export SOP_WINDOW_MS=65000;",
        'export SOP_WINDOW_MS=65000; export E0_ARM="$3"; '
        'export SOP_NEXT_READY=0; if [[ "${3:1:1}" == E ]]; then export SOP_NEXT_READY=2; fi;',
    )
    config = cluster / "config.py"
    shutil.copyfile(ROOT / "experiments/e0/config.py", config)
    change(config, 'ARMS = ("local", "joint", "live")', f"ARMS = {order!r}")
    if block in (1, 2):
        change(config, "d=[1900, 24]", "d=[1900, 80]")
    else:
        # Preserve the original review schedule, including D's actual arrival.
        (review,) = (wave for wave in WAVES if wave["name"] == "review")
        change(
            config,
            "def inputs(name, start):",
            f"WAVES = ({review!r},)\n\ndef inputs(name, start):",
        )
    change(config, 'int(name in ("local", "joint"))', "int(name in ARMS)")

    driver = tests / "workloads.py"
    change(driver, "if initial else 750", 'if initial else cfg["return_ms"]')
    change(
        driver,
        'engine="tcp",',
        'engine="tcp",\n            withhold=__import__("os").environ["E0_ARM"].startswith("p"),',
    )
    if block in (3, 4):
        # The first inspection after C returns the borrowed node. The same
        # delay controls both the real PASS and the hint sent to MetaStack.
        change(
            driver,
            "checks = {}",
            'checks = {}\n    slow_return = __import__("os").environ["E0_ARM"].startswith("l")',
        )
        change(driver, "nonlocal origin", "nonlocal origin, slow_return")
        change(
            driver,
            '                inspection.report("REVIEW:" + str(delay))',
            """                if slow_return and host == "v0009" and "c" in finished and not initial:
                    delay = 14000
                    slow_return = False
                inspection.report("REVIEW:" + str(delay))""",
        )
    # Keep inspection identifiers with the check and its async completion.
    change(driver, "delay=delay,", "delay=delay, generation=inspection.generation,")
    change(
        driver,
        'stamp("test", node=host, result="PASS",',
        'stamp("test", node=host, result="PASS", generation=inspection.generation,',
    )
    train = tests / "train.py"
    change(
        train,
        'directory = root / "checkpoints" /',
        """publish = not (init.get("withhold") and 72 < i < 168)
        directory = root / ("checkpoints" if publish else "unpublished") /""",
    )
    change(
        train,
        'atomic_json(root / "saved.json", i)',
        """atomic_json(root / ("saved.json" if publish else "unpublished.json"), i)""",
    )


def package(path, block):
    build(path, customize=lambda kit: extend(kit, block), next_ready=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("block", type=int, choices=tuple(ORDERS))
    args = parser.parse_args()
    package(args.path, args.block)
