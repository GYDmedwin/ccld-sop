"""Save the entry-point and evidence edits from the local CM copy for review."""

from difflib import unified_diff
import json
from prepare_cm import BASE, TARGET, PATCH, LOCK, signature

files = (
    "controller/distributed_job_manager.py",
    "runtime/job_state_machine.py",
    "runtime/step_receipt.py",
    "runtime/sop_cli.py",
    "runtime/sop.py",
    "runtime/transport_health.py",
    "node_management/recovery_channel.py",
    "runtime/rail_health.py",
    "launcher/fault_detection.py",
)


def lines(p):
    return p.read_text().splitlines(keepends=True)


if __name__ == "__main__":
    changed = {
        str(f.relative_to(TARGET))
        for f in TARGET.rglob("*.py")
        if not (BASE / f.relative_to(TARGET)).exists()
        or f.read_bytes() != (BASE / f.relative_to(TARGET)).read_bytes()
    }
    if changed != set(files) or any(
        not (TARGET / f.relative_to(BASE)).exists() for f in BASE.rglob("*.py")
    ):
        raise SystemExit("Unexpected CM changes. Review the set of patched files.")
    PATCH.write_text(
        "".join(
            line
            for name in files
            for line in unified_diff(
                lines(BASE / name),
                lines(TARGET / name),
                fromfile="a/cluster_manager/" + name,
                tofile="b/cluster_manager/" + name,
            )
        )
    )
    LOCK.write_text(
        json.dumps(
            dict(sha256=signature(BASE), patched_sha256=signature(TARGET)), indent=2
        )
        + "\n"
    )
