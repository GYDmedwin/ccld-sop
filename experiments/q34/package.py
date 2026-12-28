"""Reuse the Q3.3 training workload; add a stream of historical demand counters."""

from pathlib import Path
import sys, json, shutil
from experiments.q31.package import package, change
from experiments.q33.package import extend as previous
from experiments.q34.trace import snapshots

HERE = Path(__file__).resolve().parent
GROUPS = {
    "first": ["one-gap", "fixed-pair", "d262-pair", "d263-gap", "change-pair"],
    "second": ["one-pair", "fixed-gap", "d262-gap", "d263-pair", "change-gap"],
}


def extend(kit, names):
    previous(kit, names)
    shutil.copyfile(HERE / "config.py", kit / "cluster/config.py")
    (kit / "cluster/history.json").write_text(json.dumps(snapshots(), sort_keys=True))
    driver = kit / "tests/workloads.py"
    change(
        driver,
        '    snapshot("initial")',
        """    from adapters.metastack.pressure import report
    reports = list(cfg["reports"])

    def publish(ms):
        while reports and reports[0]["at_ms"]<=ms:
            rec=reports.pop(0)
            message=report(rec["day"],rec["bins"])
            e.run("scontrol","update","NodeName=v0013","Comment="+message)
            stamp("pressure", **rec)

    publish(0)
    snapshot("initial")""",
    )
    change(
        driver,
        '        for key, at in cfg["faults"].items():',
        '        publish(ms)\n        for key, at in cfg["faults"].items():',
    )


if __name__ == "__main__":
    names = sys.argv[2:] or GROUPS["first"]
    assert len(set(names)) == len(names) and set(names) <= set(sum(GROUPS.values(), []))
    package(Path(sys.argv[1]), customize=lambda kit: extend(kit, names))
