"""Additional live control. Only the counterbalanced order and quote policy differ."""
from pathlib import Path
import shutil
import sys
import subprocess

from experiments.q31.package import change, package
from experiments.equal.package import extend as base, cut, HERE
from experiments.equal.config import SCENES


def lane(i):
    return [f"{SCENES[k]}-{arm}-{block}" for block,k in ((1,i),(2,(i+1)%4))
            for arm in ("DR" if (k+block)%2==0 else "RD")]


def extend(kit):
    base(kit)
    shutil.copyfile(HERE/"rate.py",kit/"rate_script.py")
    change(kit/"cluster/config.py",'policy in "IED"','policy in "DR"')
    iso=kit/"cluster/isolated.sh"
    cut(iso, 'lane "${groups[0]}"', "rc=0\nfor pid in",
        "".join('lane "${groups[' + str(i) + ']}" ' + " ".join(lane(i)) +
                " & pids+=($!)\n" for i in range(4)))
    subprocess.run(["bash","-n",str(iso)],check=True)
    shared = kit/"adapters/sharing.py"
    cut(shared,'        from equal_trigger import publish','            self.port.move(','''        from rate_script import due, reprice
        script = os.environ["EQUAL_POLICY"] == "R"
        if script:
            key = facts.common_update, p.view.candidate()
        if (due(self.priced, *key) if script else self.priced != key):
            if script and self.priced is not None:
                work = reprice(self.script_initial, *key, p.inbox._transport_health.updates)
                if work is None:
                    self.record("script_skip", reason="incomplete_or_not_slower")
                    return
            else:
                work = Work.from_estimate(facts.common_update, benefit, dual=self.dual)
                if script:
                    self.script_initial = work
''')
    # net_s is a local safety estimate, not the script price sent to Slurm.
    compile(shared.read_text(),str(shared),"exec")


if __name__=="__main__":
    package(Path(sys.argv[1]), customize=extend, next_ready=True, priority=True, dual=True, cover=True)
