"""Runtime receipts without a manager or host controller."""

import importlib.util
import json
import os
from pathlib import Path
import sys


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp." + str(os.getpid()))
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def identities():
    missing = {}
    for name in ("cluster_manager", "adapters", "ccld_sop"):
        missing[name] = (
            importlib.util.find_spec(name) is None and name not in sys.modules
        )
    assert all(missing.values())
    parent = os.getppid()
    return dict(
        pid=os.getpid(),
        parent=parent,
        comm=Path(f"/proc/{parent}/comm").read_text().strip(),
        job=os.getenv("SLURM_JOB_ID"),
        absent=missing,
    )


def report_step(i, skipped, samples):
    spec = json.loads(os.environ["CCLD_SOP_RECEIPT"])
    path = Path(spec.pop("path"))
    with path.open("a") as file:
        print(
            json.dumps(
                dict(
                    spec,
                    kind="step_end",
                    pid=os.getpid(),
                    iteration=i,
                    skipped=skipped,
                    consumed_samples=samples,
                )
            ),
            file=file,
        )
