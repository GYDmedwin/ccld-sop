"""Produce an isolated CPU test kit from frozen sources plus this repository."""

from pathlib import Path
import hashlib, shutil, subprocess, sys, tarfile, tempfile
from tools.prepare_metastack import build, ROOT
from tools import prepare_cm

here = Path(__file__).resolve().parent
base = ROOT.parent / "outputs/CCLD-Runtime"


def previous_execution(kit, *files):
    """Only source audits rebuild the earlier, driver-dispatched experiments."""
    patch = (here / "to_execution.patch").read_text()
    if not (kit / "tests/pair_driver.py").exists():
        patch = patch.replace("tests/pair_driver.py", "tests/manager.py")
    subprocess.run(
        [
            "git",
            "apply",
            "--no-index",
            "--reverse",
            *["--include=" + name for name in files],
        ],
        input=patch,
        text=True,
        cwd=kit,
        check=True,
    )


def copy(src, dst, *ignored):
    shutil.copytree(
        src,
        dst,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", *ignored),
    )


def change(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise RuntimeError(f"baseline changed: {path.name} {old}")
    path.write_text(text.replace(old, new))


def package(
    dst,
    *,
    customize=None,
    next_ready=False,
    priority=False,
    historical=False,
    driver_dispatch=False,
    dual=False,
    cover=False,
):
    if cover and not dual:
        raise ValueError("standby cover requires dual pricing")
    if dual and (historical or not priority or not next_ready):
        raise ValueError("dual pricing requires the current priority dispatcher")
    prepare_cm.main()
    with tempfile.TemporaryDirectory() as tmp:
        kit = Path(tmp)
        build(kit / "metastack")
        # Native sources have a single build location, /ft/metastack.
        copy(ROOT / "adapters", kit / "adapters", "controller")
        copy(ROOT / "ccld_sop", kit / "ccld_sop")
        if not cover or historical or driver_dispatch:
            # The earlier single-price and archived policy kits predate
            # concurrent device review. Restore their wire format together.
            subprocess.run(
                ["git", "apply", "--no-index", "--reverse", str(here / "to_retry.patch")],
                cwd=kit, check=True,
            )
            subprocess.run(
                ["git", "apply", "--no-index", "--reverse", str(here / "to_convergence.patch")],
                cwd=kit, check=True,
            )
            subprocess.run(
                ["git", "apply", "--no-index", "--reverse", str(here / "to_delayed.patch")],
                cwd=kit, check=True,
            )
            subprocess.run(
                ["git", "apply", "--no-index", "--reverse", str(here / "to_watch.patch")],
                cwd=kit, check=True,
            )
            subprocess.run(
                ["git", "apply", "--no-index", "--reverse", str(here / "to_continuity.patch")],
                cwd=kit, check=True,
            )
            (kit / "adapters/metastack/incidents.py").unlink()
            subprocess.run(
                ["git", "apply", "--no-index", "--reverse", str(here / "to_late.patch")],
                cwd=kit, check=True,
            )
            subprocess.run(
                ["git", "apply", "--no-index", "--reverse", str(here / "to_down.patch")],
                cwd=kit, check=True,
            )
            subprocess.run(
                ["git", "apply", "--no-index", "--reverse", str(here / "to_c3.patch")],
                cwd=kit, check=True,
            )
            subprocess.run(
                ["git", "apply", "--no-index", "--reverse", str(here / "to_c2.patch")],
                cwd=kit, check=True,
            )
            subprocess.run(
                ["git", "apply", "--no-index", "--reverse", str(here / "to_c1.patch")],
                cwd=kit, check=True,
            )
            subprocess.run(
                ["git", "apply", "--no-index", "--reverse", str(here / "to_review.patch")],
                cwd=kit, check=True,
            )
        if historical or driver_dispatch:
            # Controller audits with driver dispatch predate both asynchronous
            # readback and the heartbeat ordering fix. Restore that boundary
            # first, then reverse the earlier execution and policy changes.
            subprocess.run(
                ["git", "apply", "--no-index", "--reverse", str(here / "to_stream.patch")],
                cwd=kit,
                check=True,
            )
            previous_execution(kit, "adapters/*")
        if not cover:
            subprocess.run(
                [
                    "git",
                    "apply",
                    "--no-index",
                    "--reverse",
                    str(here / "to_cover.patch"),
                ],
                cwd=kit,
                check=True,
            )
        if not dual:
            # Restore the CM and scheduler together for the single-price kits.
            subprocess.run(
                [
                    "git",
                    "apply",
                    "--no-index",
                    "--reverse",
                    str(here / "to_dual.patch"),
                ],
                cwd=kit,
                check=True,
            )
        if historical or not priority:
            # The long-handoff path is part of the current tier-aware dispatcher.
            # Restore the earlier dispatcher before reversing any older changes.
            subprocess.run(
                [
                    "git",
                    "apply",
                    "--no-index",
                    "--reverse",
                    str(here / "to_solo.patch"),
                ],
                cwd=kit / "metastack",
                check=True,
            )
        if historical:
            # Only the archive verifier requests the pre-review tree.
            subprocess.run(
                [
                    "git",
                    "apply",
                    "--no-index",
                    "--reverse",
                    str(here / "to_operations.patch"),
                ],
                cwd=kit,
                check=True,
            )
        if not priority:
            # Reproduce pre-tier studies with the exact historical controller.
            subprocess.run(
                [
                    "git",
                    "apply",
                    "--no-index",
                    "--reverse",
                    str(here / "to_priority.patch"),
                ],
                cwd=kit / "metastack",
                check=True,
            )
        if not next_ready:
            # Historical Q3 and E0 builds are checked against archived hashes.
            (kit / "metastack/next_ready.inc").unlink()
            subprocess.run(
                ["git", "apply", "--no-index", "--reverse", str(here / "to_eta.patch")],
                cwd=kit / "metastack",
                check=True,
            )
        for f in ("src", "cpu", "cc-runtime", "cluster", "tests", "runtime"):
            copy(base / f, kit / f)
        shutil.copyfile(here / "inventory.py", kit / "cluster/inventory.py")
        copy(prepare_cm.TARGET, kit / "hcu-training-reliability/cluster_manager")
        for name in ("workloads", "cm_live", "tcp_worker", "tcp_health"):
            shutil.copyfile(here / (name + ".py"), kit / "tests" / (name + ".py"))
        collect = kit / "tests/collect.py"
        change(collect, "for key in ['b','d','e']:", "for key in ['a']:")
        change(
            collect,
            "for key in ['a','c']:",
            """    for folder in ("steps","observations","events"):
        if (Path(key)/folder).exists():
            shutil.copytree(Path(key)/folder,target/key/folder)
for key in ["c"]:""",
        )
        cluster = kit / "cluster"
        iso = cluster / "isolated.sh"
        change(iso, 'PYTHONPATH="/torch', 'PYTHONPATH="/ft:/torch')
        change(
            iso, "trials=(slow-dynamic slow-fixed0)", "trials=(fast-fixed0 slow-fixed0)"
        )
        inside = cluster / "inside.sh"
        change(
            inside,
            "    patch --batch",
            "    sha256sum -c /ft/metastack/native.sha256\n    patch --batch",
        )
        change(inside, "cp /ft/metastack/ccld_async.inc", "cp /ft/metastack/*.inc")
        change(
            inside,
            "    command -v ld",
            "    (cd /ft; sha256sum -c kit.sha256 > /result/source-check.txt)\n    command -v ld",
        )
        reuse = cluster / "reuse.sh"
        change(reuse, "flock -w 1440", "flock -n")
        change(
            reuse,
            "eligible(){",
            """eligible(){
    [[ $(squeue -h -u "$(id -un)" -t RUNNING -j "$j" -o "%j" |awk '{print $1}') == test ]]
    raw=$(scontrol -o show step "$j")
    [[ "$raw" == *"StepId=$j."* ]]
    while read -r id list; do
        [[ $id == *.extern || $id == *.batch ]] && continue
        [[ "$id" == "$j".* && -n "$list" ]]
        names=$(scontrol show hostnames "$list")
        if grep -Fxq "$n" <<<"$names"; then echo "OCCUPIED $id"; exit 42; fi
    done <<<"$(awk '/StepId=/ {id="";list="";for(i=1;i<=NF;i++){if($i~/^StepId=/)id=substr($i,8);if($i~/^NodeList=/)list=substr($i,10)}print id,list}' <<<"$raw")"
    scontrol -o show node "$n" | tr ' ' '\\n' |grep -E '^(FreeMem|CPULoad|State)='
""",
        )
        change(
            reuse,
            "bash idle;sleep 2;bash idle",
            """for i in 1 2;do bash idle; /opt/hyhal/bin/hy-smi --showpids 2>&1 | grep -iE "no .*pid|no .*process"; /opt/hyhal/bin/hy-smi --showmeminfo vram 2>/dev/null | grep "Total Used Memory" | xargs; cat /proc/loadavg; if [[ $i == 1 ]];then sleep 2;fi;done""",
        )
        if customize:
            customize(kit)
        if historical or driver_dispatch:
            previous_execution(
                kit,
                *(
                    f
                    for f in (
                        "tests/cm_live.py",
                        "tests/manager.py",
                        "tests/pair_driver.py",
                        "rigid.py",
                    )
                    if (kit / f).is_file()
                ),
            )
        (kit / "kit.sha256").write_text(
            "".join(
                hashlib.sha256(p.read_bytes()).hexdigest()
                + "  "
                + str(p.relative_to(kit))
                + "\n"
                for p in sorted(kit.rglob("*"))
                if p.is_file()
            )
        )
        with tarfile.open(dst, "x:gz", format=tarfile.GNU_FORMAT) as f:
            for p in sorted(kit.iterdir()):
                f.add(p, arcname=p.name)


if __name__ == "__main__":
    package(Path(sys.argv[1]))
