"""One isolated timeline per trial. Never assign a borrower or a winner here."""

import argparse
from pathlib import Path
import shutil

from experiments.eta_live.package import extend as live, ORDERS as OLD
from experiments.eta_stream.config import ORDERS, WAVES, FOLLOW
from experiments.q31.package import change, package as build


def extend(kit, block):
    live(kit, 3)
    cluster, tests = kit / "cluster", kit / "tests"
    change(cluster / "isolated.sh", " ".join(OLD[3]), " ".join(ORDERS[block]))
    shutil.copyfile(Path(__file__).with_name("config.py"), cluster / "config.py")
    (cluster / "stream_base.py").write_text(f"WAVES = {WAVES!r}\n")
    change(
        tests / "lab.py",
        'if key in ("b", "d") else',
        'if key == "b" or key in cfg.get("arrivals", {}) else',
    )
    change(
        tests / "collect.py",
        '("a","b","d","a/next")',
        repr(("a", "b", "d", *FOLLOW, "a/next")),
    )
    change(tests / "collect.py", '["h","c"]', '["h","c","z"]')
    change(
        cluster / "inner.sh",
        "for n in a b c d e h;",
        "for n in a b c d h z " + " ".join(FOLLOW) + ";",
    )
    driver = tests / "workloads.py"
    change(driver, "95_000_000_000", "170_000_000_000")
    change(driver, "until(progress, 122)", "until(progress, 184)")
    change(
        driver,
        "        for k, at in cfg",
        """        if ms >= cfg["late_ms"] and "z" not in jobs:
            stamp("late", key="z")
            z = training("z", ["v0011", "v0012", "v0013"], None)
            labels["z"] = ["zagent", "zcm"]
            emit(z / "window.json", dict(window, end_ns=begin + cfg["end"]["z"] * 1_000_000))
        for k, at in cfg""",
    )
    change(
        driver,
        "                complete(k)",
        """                complete(k)
                stamp("complete_ack", key=k)""",
    )
    change(
        driver,
        "            del checks[host]",
        """            stamp("pass_ack", node=host, generation=inspection.generation)
            del checks[host]""",
    )
    # Matched two-slot experiment. When A exchanges a host, the old host
    # inherits its pool slot. Once A finishes, the replacement is inspected
    # and returned to ordinary inventory under the same lock before dispatch.
    # Do not create a third circulating standby for just the moving arm.
    controller = kit / "metastack/ccld_async.inc"
    change(
        controller,
        "    if (next==SOP_READY) _live_refill(n);",
        """    if (next==SOP_READY) {
        _live_refill(n);
        for (unsigned i=0;i<sop.count;i++) {
            sop_req_t *r=&sop.queue[i];
            if (r->stage==SOP_ACK && r->source && r->slot==n) {
                _sop_set(n,SOP_NORMAL,0,"handover_normal");
                break;
            }
        }
    }""",
    )
    for file in [driver, tests / "lab.py", tests / "collect.py", cluster / "config.py"]:
        compile(file.read_text(), str(file), "exec")


def package(path, block):
    build(path, customize=lambda kit: extend(kit, block), next_ready=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("block", type=int, choices=tuple(ORDERS))
    args = parser.parse_args()
    package(args.path, args.block)
