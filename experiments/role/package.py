"""Prepare a disposable Slurm FrontEnd kit with the same binaries for all arms."""
from pathlib import Path
import shutil
import subprocess
import sys

from experiments.cover.package import extend as cover
from experiments.q31.package import change, package
from experiments.role import semantic, upstream

HERE = Path(__file__).resolve().parent


def extend(kit):
    cover(kit)
    change(kit / "metastack/joint.inc", "#define SOP_COVER_CONTROL 1\n", "")
    cluster = kit / "cluster"
    inside = cluster / "inside.sh"
    content = inside.read_text()
    # No communication library required by the CPU executor.
    inside.write_text(content[:content.index("    (cd /ft/cpu/host")] +
                      content[content.index("    python3 -B -c 'from cluster_manager"):])
    inner = cluster / "inner.sh"
    content = inner.read_text().replace("v[0001-0013]", "v[0001-0005]").replace(
        "num_virtual=13", "num_virtual=5")
    inner.write_text(content[:content.index("python3 -B /ft/cluster/config.py ")] +
                     "export SOP_RESERVED=1 SOP_PROTECT=1 SOP_POLICY=standby\n" +
                     content[content.index("CCLD_ARBITRATION="):content.index("parent=$OUT")] +
                     'python3 -B -u /ft/role_trial.py "$3"\n')
    iso = cluster / "isolated.sh"
    content = iso.read_text().replace('run_case calibrate "${groups[0]}"\n', '')
    header = content[:content.index("pids=()\n")+len("pids=()\n")]
    tail = content[content.index("rc=0\nfor pid in"):]
    for lane in range(4):
        tests = []
        for i, condition in enumerate(["pass-1", "fail-1", "fail-2", "pass-2"]):
            tests.append("ABCD"[(lane+i) % 4] + "-" + condition)
        # Positive control. Replace the local policy by the same script as A
        # while retaining the ownership protocol. Each pair uses opposite lanes.
        tests.append("E-" + ("pass", "fail")[lane % 2] + "-" + str(lane // 2 + 1))
        header += 'lane "${groups[' + str(lane) + ']}" ' + " ".join(tests) + " & pids+=($!)\n"
    iso.write_text(header + tail)
    for script in (inside, inner, iso):
        subprocess.run(["bash", "-n", str(script)], check=True)
    upstream.stage(kit)
    semantic.stage(kit)
    shutil.copyfile(HERE / "trial.py", kit / "role_trial.py")
    shutil.copyfile(HERE / "worker.py", kit / "worker.py")
    shutil.copyfile(HERE.parent / "dual/rigid.py", kit / "rigid.py")


if __name__ == "__main__":
    package(Path(sys.argv[1]), customize=extend, next_ready=True,
            priority=True, dual=True, cover=True)
