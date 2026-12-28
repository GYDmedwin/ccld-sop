"""Q3.1–Q3.3 acceptance kit. Reuse the native build, CM and Q3.5 lab runner."""

import shutil, sys
from pathlib import Path
from experiments.q31.package import package, change
from experiments.q35.package import extend as previous
from experiments.q3_joint.config import WAVES

HERE = Path(__file__).resolve().parent


def extend(kit):
    previous(kit, ["live"], waves=WAVES)
    c, tests = kit / "cluster", kit / "tests"
    # Wait only on the shared project file lock. No new allocation or
    # queued step. The existing eligibility checks all occur after this.
    change(c / "reuse.sh", "flock -n 9", "flock -w 330 9")
    for src, dest in [("config.py", c), ("between.py", tests), ("workloads.py", tests)]:
        shutil.copyfile(HERE / src, dest / src)
    change(
        c / "inner.sh",
        'mv a b c d events.jsonl window.json driver.log "done.$wave/"',
        'for f in a b c d h events.jsonl window.json driver.log; do if [[ -e "$f" ]]; then mv "$f" "done.$wave/"; fi; done',
    )
    change(c / "inner.sh", "for n in a b c d e;", "for n in a b c d e h;")
    change(
        tests / "base_work.py",
        'MICRO_BATCH="2",',
        'MICRO_BATCH=str(cfg.get("micro", {}).get(root.name, 2)),',
    )
    change(tests / "collect.py", 'else ("b","d")):', 'else ("a","b","d","a/next")):')
    change(tests / "collect.py", 'else ["a","c"]):', 'else ["h","c"]):')
    # A process-launch stall after native delivery. Do not fabricate a receipt
    # or a controller decision. Continue using the existing supervisor hold path.
    change(
        kit / "runtime/agent.py",
        "while not (root/'plan.json').exists():",
        """while not (root/'plan.json').exists() or (root/'block-launch').exists():""",
    )
    change(
        kit / "runtime/agent.py",
        "                mark('held',",
        """                if (root/'plan.json').exists():
                    need(get('plan.json')['request']==h['request'],'foreign activation')
                    mark('launch_blocked', request=h['request'])
                mark('held',""",
    )


if __name__ == "__main__":
    package(Path(sys.argv[1]), customize=extend)
