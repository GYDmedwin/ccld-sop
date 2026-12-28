"""Source for the Slurm launcher study inside the existing CPU-only private cluster."""

from pathlib import Path
import shutil
import subprocess
import sys

from experiments.equal.package import cut, extend as build_base
from experiments.q31.package import change, package

HERE = Path(__file__).resolve().parent


def common(kit):
    build_base(kit)
    cluster = kit / "cluster"
    inner, iso, inside = (
        cluster / f"{name}.sh" for name in ("inner", "isolated", "inside")
    )
    # Build and run without adding CM to the namespace or to the Python path.
    for name in ("hcu-training-reliability", "adapters", "ccld_sop"):
        shutil.rmtree(kit / name)
    change(iso, ":$D/cm/hcu-training-reliability:", ":")
    change(iso, '--bind "$t/stack" "$D"', '--bind "$t/stack" "$D" --tmpfs "$D/cm"')
    cut(
        inside,
        "    CM=",
        '    cd "$D/ms"',
        """    (cd /ft; sha256sum -c kit.sha256 > /result/source-check.txt)
""",
    )
    cut(
        inside,
        "    (cd /ft/cpu/host",
        "    python3 -B /ft/runtime/kernel",
        """    sha256sum "$D/usr/sbin/slurmctld" /ft/metastack/* > /result/versions.txt
    python3 -B -c 'from importlib.util import find_spec; assert all(find_spec(m) is None for m in ("cluster_manager","ccld_sop","adapters"));print("NO_CM")'
""",
    )
    cut(inner, "python3 -B -c 'from cluster_manager", "export SOP_RESERVED", "")
    cut(inner, 'case "$3" in', "CCLD_ARBITRATION=", "")
    return inner, iso


def probe(kit):
    inner, iso = common(kit)
    shutil.copyfile(HERE / "probe.sh", kit / "cluster/probe.sh")
    cut(
        inner,
        "rc=0\npython3",
        'kill -0 "$controller" "$daemon"',
        "source /ft/cluster/probe.sh\n",
    )
    cut(
        iso,
        "run_case calibrate",
        "rc=0\nfor pid in",
        'run_case probe "${groups[0]}"\npids=()\n',
    )
    for f in (inner, iso):
        subprocess.run(["bash", "-n", str(f)], check=True)


def study(kit):
    from experiments.direct.config import lane

    inner, iso = common(kit)
    tests = kit / "tests"
    for file in tests.glob("*.py"):
        if file.stem not in (
            "lab",
            "train",
            "transport",
            "workloads",
            "collect",
            "pair",
            "base_work",
        ):
            file.unlink()
    for name in ("port", "price", "neutral", "launch"):
        shutil.copyfile(HERE / (name + ".py"), tests / (name + ".py"))
    for name in ("pair", "base_work", "transport"):
        change(
            tests / (name + ".py"),
            "from cluster_manager.runtime.sop import atomic_json",
            "from neutral import atomic_json",
        )
    change(
        tests / "transport.py",
        "from cluster_manager.runtime.step_receipt import report_step",
        "from neutral import report_step, identities",
    )
    change(
        tests / "transport.py",
        "pid = os.getpid()",
        """pid = os.getpid()
atomic_json(root / f"identity-{rank}.json",identities())""",
    )
    change(tests / "collect.py", "from export import extract", "")
    change(
        inner,
        "export SOP_RESERVED=2",
        'python3 -B /ft/cluster/config.py "$3" "$OUT/provision.json"\nexport SOP_RESERVED=2',
    )
    shutil.copyfile(HERE / "config.py", kit / "cluster/config.py")
    driver = tests / "workloads.py"
    cut(
        driver,
        "    private = k ==",
        "    init = dict(job=",
        """    assert k=="a"
    program = "exec python3 -B -u /ft/tests/launch.py " + cfg["arm"]
    j = jobs[k] = e.run("sbatch","--parsable","--no-requeue","--no-kill",
        "--time=00:03:00","--partition=emulated","--job-name=train-a",
        "-N2","-n2","--ntasks-per-node=1","-c1","-w",",".join(hosts),
        "--mem=1024M","--gres=gpu:8","--output="+str(folder/"batch.log"),"--wrap="+program)
    assert j.isdecimal()
    def running():
        state_now = state(j)["JobState"]
        if state_now not in ("PENDING","RUNNING","CONFIGURING"):
            raise ValueError(state_now)
        return state_now=="RUNNING"
    until(running,12)
    assert e.inspect(j)[1]==hosts
""",
    )
    cut(
        driver,
        "    else:\n        init.update(",
        "def trial(stack):",
        """    emit(folder/"allocation.json",init)
    return folder


""",
    )
    cut(driver, "    labels = {k:", "    labels.update", '    labels = {"a":[]}\n')
    change(driver, '"manager.json"', '"batch.json"')
    change(
        driver,
        "    until(lambda: all(p.exists() for p in ready))",
        """    def started():
        if all(p.exists() for p in ready):
            return True
        assert state(jobs["a"])["JobState"]=="RUNNING"
    until(started,30)""",
    )
    change(
        driver,
        "        for k, names in labels.items():",
        """        for k, names in labels.items():
            if k=="a":
                if k not in finished:
                    job=e.fields(e.run("scontrol","-o","show","job",jobs[k]))
                    assert job["BatchFlag"]=="1" and job["JobState"] in ("RUNNING","COMPLETING","COMPLETED"),job
                    if job["JobState"]=="COMPLETED":
                        assert job["ExitCode"]=="0:0"
                        stamp("batch_exit", job=jobs[k], state=job["JobState"], exitcode=job["ExitCode"], batch=job["BatchFlag"])
                        finished.add(k)
                continue""",
    )
    cut(driver, '        if cfg.get("cancel")', "        for host, (due,", "")
    change(
        kit / "cluster/expand.py",
        "('salloc','squeue','sinfo','scontrol')",
        "('salloc','squeue','sinfo','scontrol','sbatch')",
    )
    change(
        inner,
        "tail -10 driver.log",
        """tail -10 driver.log
if [[ -f a/batch.log ]];then tail -30 a/batch.log >"$OUT/batch.log";fi
grep -E 'JobId=|[Bb]atch|error:' ctld.log|tail -80 >"$OUT/batch-ctld.log" || :""",
    )
    cut(
        iso,
        'lane "${groups[0]}"',
        "rc=0\nfor pid in",
        "".join(
            'lane "${groups['
            + str(i)
            + ']}" '
            + " ".join(lane(i)[:1] if "--small" in sys.argv else lane(i))
            + " & pids+=($!)\n"
            for i in range(4)
        ),
    )
    for f in (inner, iso, kit / "cluster/inside.sh"):
        subprocess.run(["bash", "-n", str(f)], check=True)
    for f in tests.glob("*.py"):
        compile(f.read_text(), str(f), "exec")


def resize(kit):
    study(kit)
    shutil.copyfile(HERE / "frontend.patch", kit / "cluster/frontend.patch")
    inside = kit / "cluster/inside.sh"
    change(
        inside,
        "    cd src/slurmctld",
        """    patch --batch -p1 < /ft/cluster/frontend.patch
    make -C src/stepmgr -j3 libstepmgr.la > /result/stepmgr.log 2>&1 || { tail -15 /result/stepmgr.log;exit 7; }
    cd src/slurmctld""",
    )
    change(
        inside,
        "    cp /ft/cluster/expand.py",
        """    grep -aq "DIRECT_BATCH retained" "$D/usr/sbin/slurmctld"
    cp /ft/cluster/expand.py""",
    )
    change(
        kit / "cluster/inner.sh",
        "'JobId=|[Bb]atch|error:'",
        "'JobId=|[Bb]atch|DIRECT_BATCH|error:'",
    )
    subprocess.run(["bash", "-n", str(inside)], check=True)


if __name__ == "__main__":
    package(
        Path(sys.argv[1]),
        customize=probe if "--probe" in sys.argv else resize,
        next_ready=True,
        priority=True,
        dual=True,
        cover=True,
    )
