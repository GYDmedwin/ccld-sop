"""Build a paired private-controller CPU experiment on top of ETA Stream."""

from pathlib import Path
import shutil
import sys
import subprocess

from experiments.cover.config import LANES, POLICIES
from experiments.q31.package import package, change
from experiments.eta_stream.package import extend as stream

HERE = Path(__file__).resolve().parent


def extend(kit, reverse=False):
    stream(kit, 1)
    cluster, tests = kit / "cluster", kit / "tests"
    shutil.copyfile(HERE / "config.py", cluster / "config.py")
    change(
        tests / "manager.py",
        '        profile=init.get("profile"),',
        '        profile=init.get("profile"),\n        dual=init.get("engine") == "tcp",',
    )
    # An existing trial-only switch allows one comparison without an ETA.
    src = kit / "metastack/joint.inc"
    src.write_text("#define SOP_COVER_CONTROL 1\n" + src.read_text())
    inner = cluster / "inner.sh"
    old = next(
        x for x in inner.read_text().splitlines() if "export SOP_WINDOW_MS=" in x
    )
    change(
        inner,
        old,
        """if [[ "$3" != calibrate ]];then
    export SOP_WINDOW_MS=65000 E0_ARM="$3" SOP_NEXT_READY=2
    case "$3" in
        *-S) export SOP_COVER_MS=0 ;;
        *-E) export SOP_COVER_MS=5000 ;;
        *-U) export SOP_COVER_MS=unlimited ;;
        *) exit 11 ;;
    esac
    echo "$SOP_COVER_MS" >"$OUT/cover"
fi""",
    )
    # Start both public positions through real, generation-scoped checks.
    # H takes the first one. The second position has its own delayed PASS.
    driver = tests / "workloads.py"
    text = driver.read_text()
    text = (
        text[: text.index("    checks = {}")]
        + """    inspection.report("PASS")
    extra = inv.check("v0009")
    extra.report("REVIEW:" + str(cfg["initial_ms"] + 300))
    checks = {"v0009": (cfg["initial_ms"], extra)}
    initial_return = True
"""
        + text[text.index('    snapshot("initial")') :]
    )
    text = text.replace(
        "nonlocal origin, slow_return", "nonlocal origin, initial_return"
    )
    text = (
        text[: text.index("                initial = host ==")]
        + """                hint = delay = cfg["return_ms"]
                if host == "v0010" and initial_return:
                    hint, delay = cfg["hint_ms"], cfg["physical_ms"]
                    initial_return = False
                inspection.report("REVIEW:" + str(hint))
"""
        + text[text.index("                checks[host] = ((now()") :]
    )
    text = text.replace(
        "delay=delay, generation=", "hint=hint, delay=delay, generation="
    )
    driver.write_text(text)
    # One common calibration, then four fresh namespaces at a time. Disjoint
    # CPU sets within one approved job step, rotated orders across workloads.
    iso = cluster / "isolated.sh"
    text = iso.read_text().replace(
        "timeout -k 4 356 bwrap", 'taskset -c "$cpus" timeout -k 4 240 bwrap'
    )
    assert 'taskset -c "$cpus"' in text
    top, tail = text.split("sandbox build\n")
    trial = tail.split('for id in "${trials[@]}"; do\n', 1)[1].rsplit("done", 1)[0]
    text = (
        top
        + """
[[ "$2" == smoke ]]
mapfile -t groups < <(python3 -c 'import os
ids=sorted(os.sched_getaffinity(0))
assert len(ids)>=48,ids
for i in range(4):print(",".join(map(str,ids[i*12:i*12+12])))')
[[ "${#groups[@]}" == 4 ]]
printf '%s\\n' "${groups[@]}" >"$t/result/affinity"
cpus=${groups[0]}
sandbox build
run_case() {
    local id=$1 cpus=$2 rc=0 w
"""
        + trial
        + """
}
run_case calibrate "${groups[0]}"
lane() {
    local cores=$1; shift
    for item in "$@";do run_case "$item" "$cores"; done
}
pids=()
"""
    )
    for i, (scene, order) in enumerate(LANES):
        cells = " ".join(scene + "-" + c for c in (order[::-1] if reverse else order))
        text += f'lane "$' + "{groups[" + str(i) + ']}" ' + cells + " & pids+=($!)\n"
    text += 'rc=0\nfor pid in "${pids[@]}";do wait "$pid" || rc=$?;done\nexit "$rc"\n'
    iso.write_text(text)
    reuse = cluster / "reuse.sh"
    change(reuse, "flock -w 330 9", "flock -n 9")
    change(reuse, " --overlap --exact", " --exact")
    change(reuse, "-c12 --mem=32G", "-c48 --mem=96G")
    step = cluster / "step.sh"
    change(
        step,
        'bash "$tmp/ft/cluster/isolated.sh" "$tmp" "$5" >"$tmp/result/build-run.log" 2>&1 || rc=$?',
        'bash "$tmp/ft/cluster/isolated.sh" "$tmp" "$5" 2>&1 | tee "$tmp/result/build-run.log" || rc=$?',
    )
    for path in [driver, cluster / "config.py", tests / "manager.py"]:
        compile(path.read_text(), str(path), "exec")
    for path in [inner, iso, reuse, step]:
        subprocess.run(["bash", "-n", str(path)], check=True)


if __name__ == "__main__":
    package(
        Path(sys.argv[1]),
        customize=lambda k: extend(k, "--reverse" in sys.argv),
        next_ready=True,
        priority=True,
        dual=True,
        cover=True,
    )
