"""Run the patched CM supervisor and framework hook in real local children."""

import json, os, sys, subprocess
import pytest
from tools import replay_cm as cm


@pytest.mark.parametrize("fault", [False, True])
def test_supervised_hook_reports_independently(tmp_path, fault):
    cm.create_inbox(
        tmp_path,
        dict(job="mixed", attempt="smoke", epoch=0, step_receipts=True),
        dict(world_size=1, groups=[dict(axis="DP", ranks=[0])]),
    )
    env = dict(
        os.environ,
        RANK="0",
        LOCAL_RANK="0",
        WORLD_SIZE="1",
        CCLD_SOP_Q2="plan",
        INTERVAL_MONITOR="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join(
            map(str, [cm.ROOT / ".build", cm.ROOT, cm.RUNTIME / "cc-runtime"])
        ),
        BREAK_WRITER=str(int(fault)),
    )
    # Close only the temporary test's step path. No artificial command in the CM.
    child = """
import json, os, time
from pathlib import Path
from cluster_manager.runtime.step_receipt import report_step
p=Path(json.loads(os.environ['CCLD_SOP_RECEIPT'])['path'])
report_step(1,0,4)
if os.environ['BREAK_WRITER']=='1':
    p.parent.rename(p.parent.with_name('closed'))
    report_step(2,0,8)
    p.parent.with_name('closed').rename(p.parent)
for _ in range(80):
    file=p.parents[1]/'observations'/p.name
    if file.exists() and file.read_text().endswith('\\n'):break
    time.sleep(0.05)
else:raise TimeoutError("no writer observation")
"""
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "cluster_manager.runtime.sop_cli",
            "supervise",
            str(tmp_path),
            "--",
            sys.executable,
            "-B",
            "-c",
            child,
        ],
        check=True,
        env=env,
        timeout=15,
    )
    proc, exit_ = cm.lines(next((tmp_path / "events").glob("*.jsonl")))
    assert exit_["code"] == 0
    row = cm.lines(tmp_path / "observations" / (proc["instance"] + ".jsonl"))[-1]
    assert row["kind"] == ("input_gap" if fault else "step_observation")
    assert row["iteration"] == (2 if fault else 1)
    assert row["pid"] == proc["pid"]
    m = cm.manager(tmp_path, cm.Site([], []))
    plan, _ = cm.tick(m)
    coverage = cm.read(tmp_path / "cm-status.json")["step_observation"]
    assert coverage["valid"] == (not fault)
    assert coverage["writer_failed"] == ([0] if fault else [])
    assert plan["action"] == ("WAIT" if fault else "CONTINUE")
