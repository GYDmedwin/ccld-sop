"""Private CPU comparison. Reuse Cover's topology-independent paths and isolation."""
from pathlib import Path
import shutil
import subprocess
import sys

from experiments.cover.package import extend as cover
from experiments.q31.package import change, package
from experiments.equal.config import lane

HERE = Path(__file__).resolve().parent


def cut(path, start, stop, new):
    text = path.read_text()
    i = text.index(start)
    j = text.index(stop, i)
    path.write_text(text[:i] + new + text[j:])


def extend(kit):
    cover(kit)
    change(kit/"metastack/joint.inc", "#define SOP_COVER_CONTROL 1\n", "")
    cluster, tests = kit/"cluster", kit/"tests"
    shutil.copyfile(HERE/"config.py",cluster/"config.py")
    shutil.copyfile(HERE/"trigger.py",kit/"equal_trigger.py")
    inner, iso = cluster/"inner.sh", cluster/"isolated.sh"
    change(inner,"v[0001-0013]","v[0001-0004]")
    change(inner,"num_virtual=13","num_virtual=4")
    cut(inner, "python3 -B /ft/cluster/config.py ", "CCLD_ARBITRATION=", """python3 -B /ft/cluster/config.py "$3" "$OUT/provision.json"
export SOP_RESERVED=2 SOP_PROTECT=0 SOP_POLICY=standby SOP_NEXT_READY=2
case "$3" in
  calibrate) export EQUAL_POLICY=D ;;
  *) export EQUAL_POLICY=${3: -3:1} ;;
esac
""")
    cut(inner,"parent=$OUT","line=$(wc -l", "")
    cut(inner,"if [[ $wave != calibrate ]];then","if grep -q 'error: select_g", """tail -n +$((line+1)) ctld.log | grep SOP_ASYNC > "$OUT/controller.log" || :
kill -0 "$controller" "$daemon"
""")
    cut(iso, 'lane "${groups[0]}"', "rc=0\nfor pid in",
        "".join('lane "${groups[' + str(i) + ']}" ' + " ".join(lane(i)) +
                " & pids+=($!)\n" for i in range(4)))
    change(tests/"lab.py", '"normal-b", "v0005"', '"normal-b", "v0004"')
    driver = tests/"workloads.py"
    change(driver,'withhold=__import__("os").environ["E0_ARM"].startswith("p"),',
           'withhold=cfg["withhold"], later_ms=cfg["later_ms"],')
    cut(driver,'    training("h",','    if cfg.get("tcp"):', '')
    cut(driver,'    ready = [Path(k)','    if "a" in jobs:', '    ready = []\n')
    cut(driver,'    host = "v0010"','    snapshot("initial")',"""    checks = {}
    for host, at in (("v0003",cfg["initial_ms"]),("v0004",cfg["next_ms"])):
        assert inv.inspect(host)
        inspection = inv.check(host)
        inspection.report("REVIEW:" + str(at + 300))
        checks[host] = (at,inspection)
""")
    cut(driver,'    sent, killed, finished','        for k, (at, cap)',"""    finished = set()

    def progress():
        ms = (now() - begin) / 1e6
""")
    change(driver,'NodeName=v0013','NodeName=v0001')
    cut(driver,'                if host == "v0010"', '                inspection.report("REVIEW:', '')
    change(driver,'    assert killed == set(cfg["faults"])\n','')
    change(tests/"train.py",'time.sleep(init["delay_ms"] / 1000)',
           'time.sleep((init["delay_ms"] if i < 89 else init["later_ms"]) / 1000)')
    # Keep the exact D condition for the full arm. The two launcher rules
    # operate only on the identity of an already safe, priced proposal.
    shared = kit/"adapters/sharing.py"
    change(shared,'        if self.priced != key:', '''        import os
        from equal_trigger import publish
        decision = publish(os.environ["EQUAL_POLICY"], self.priced, key)
        if not decision and self.priced != key and getattr(self, "observed", None) != key:
            self.record("unsent", update=facts.common_update, key=list(key),
                        work=asdict(Work.from_estimate(facts.common_update, benefit, dual=self.dual)))
        self.observed = key
        if decision:''')
    for script in [inner,iso]:
        subprocess.run(["bash","-n",str(script)],check=True)
    for f in (driver, tests/"train.py",shared):
        compile(f.read_text(),str(f),"exec")


if __name__ == "__main__":
    package(Path(sys.argv[1]), customize=extend, next_ready=True,
            priority=True, dual=True, cover=True)
