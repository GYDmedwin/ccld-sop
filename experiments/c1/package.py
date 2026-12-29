"""Compose the isolated C1 run from the existing Q3.1 and Q3.2 launchers."""

import argparse
from pathlib import Path
import shutil

from experiments.q31.package import change, package
from experiments.q32.package import extend


def build(kit):
    here = Path(__file__).parent
    extend(kit, ["joint"])
    lab, cluster = kit / "tests", kit / "cluster"
    for name in ("trial", "cycle"):
        shutil.copyfile(here / f"{name}.py", lab / f"{name}.py")
    shutil.copyfile(here.parent / "inspection/incident.py", lab / "incident.py")
    change(lab / "incident.py", '== "CHECKING", review', '== "inspect_on_return", review')
    inner = cluster / "inner.sh"
    line = next(s for s in inner.read_text().splitlines() if s.startswith("PartitionName="))
    change(inner, line, "\n".join(
        line.replace("emulated", name).replace("Default=YES", "Default=YES" if i == 2 else "Default=NO")
        + f" PriorityTier={i}" for i, name in enumerate(("standard", "emulated", "urgent"), 1)
    ))
    change(inner, "export SOP_RESERVED SOP_PROTECT SOP_POLICY",
           "export SOP_RESERVED SOP_PROTECT SOP_POLICY SOP_NEXT_READY=2")
    change(inner, "for n in a b c d e;", "for n in a b c d e h;")
    change(inner, '    cat driver.log > "$OUT/driver.log"',
           '    cat driver.log > "$OUT/driver.log"\n    python3 -B /ft/tests/collect.py || true')
    # Native expansion must be in the parent's partition. The two tiers
    # belong to the waiting jobs; no per-request priority is injected.
    change(cluster / "expand.py", "'--partition=emulated',",
           """'--partition='+(fields(run('scontrol','-o','show','job',dep))['Partition']
            if dep else {'train-c':'standard','train-h':'urgent'}.get(name,'emulated')),""")
    pair = lab / "pair.py"
    change(pair, '    emit(d / "allocation.json", dict(activation, updates=total))',
           '''    # Include the same controlled startup delay in calibration and actual handoffs.
    time.sleep(12.2)
    prior = get(folder / "allocation.json")
    emit(d / "allocation.json", dict(activation, updates=total,
        profile=prior.get("profile"), delay_ms=prior["delay_ms"],
        faults=prior.get("faults", 0)))''')
    train = lab / "train.py"
    change(train, 'if i == 41 and not epoch and (init["delay_ms"] or init.get("reroute")):',
           'if i == start + 41 and epoch < init.get("faults", 0):')
    change(train, "if i == 41 and lane:", "if i == start + 41 and lane:")
    change(train, "if rank == 0 and not epoch and i % 8 == 0:",
           'if rank == 0 and (not epoch or epoch < init.get("faults", 0)) and i % 8 == 0:')
    manager = lab / "manager.py"
    text = manager.read_text()
    text = text[:text.index("    channel = Shared(")] + """
    from cycle import drive
    drive(m, root, init, drive_pair)


def drive_pair(m, init, session, root, procs):
""" + text[text.index("    m.log_monitor.train_samples"):]
    manager.write_text(text)
    change(manager, "    procs = spawn(root)", "    procs = procs or spawn(root)\n    continuing = False")
    change(manager, '                last = joined(root / "next", procs)',
           '''                if init["epoch"] + 1 < init["faults"]:
                    continuing = True
                    return procs
                last = joined(root / "next", procs)''')
    change(manager, 'session.record("complete", epoch=1,', 'session.record("complete", epoch=init["epoch"]+1,')
    change(manager, 'session.record("complete", epoch=0,', 'session.record("complete", epoch=init["epoch"],')
    change(manager, "        for proc in procs:", "        for proc in (() if continuing else procs):")
    path = lab / "workloads.py"
    path.write_text(path.read_text().split("def normal(")[0] + """
with ExitStack() as stack:
    base_work.stack = stack
    assert not e.run("squeue", "-h", "-o", "%i")
    if cfg["scene"] == "calibrate":
        calibrate()
    else:
        from trial import run
        run(complete, state, nodes)
""")
    from experiments.c2.package import install
    install(kit)
    # Retain evidence from every generation. Never export model files.
    change(lab / "collect.py", '("a","b","d","a/next")',
           '("a","b","e","a/next","e/next","a/next/next")')
    change(lab / "collect.py", 'for key in (["c"] if Path("c").exists() else []):',
           'for key in [k for k in ("c","h") if Path(k).exists()]:')
    change(lab / "collect.py", "    if (p/'hold.json').is_file():",
           """    if not (p/'committed.json').exists():continue
    if (p/'hold.json').is_file():""")


def legacy_merge(kit):
    """Negative control for the pinned FrontEnd plugin. Keep the same scheduler."""
    build(kit)
    controller = kit / "metastack/ccld_async.inc"
    text = controller.read_text()
    start = text.index("#ifdef HAVE_FRONT_END", text.index("static void _sop_merged("))
    end = text.index("#endif\n", start) + len("#endif\n")
    assert "g->total_gres=total;" in text[start:end]
    controller.write_text(text[:start] + text[end:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--legacy-merge", action="store_true", help=legacy_merge.__doc__)
    args = parser.parse_args()
    package(
        args.output,
        customize=legacy_merge if args.legacy_merge else build,
        next_ready=True, priority=True, dual=True, cover=True,
    )
