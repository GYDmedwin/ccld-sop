"""Build an isolated CM tree from the frozen Q1 sources without editing the archive."""

from pathlib import Path
import hashlib, json, os, shutil, subprocess, tempfile

ROOT = Path(__file__).resolve().parents[1]
BASE = (
    ROOT.parent
    / "outputs"
    / "CCLD-Runtime"
    / "hcu-training-reliability"
    / "cluster_manager"
)
PATCH = ROOT / "adapters" / "cm.patch"
LOCK = ROOT / "adapters" / "cm-source.json"
TARGET = ROOT / ".build" / "cluster_manager"


def signature(path):
    files = sorted(path.rglob("*.py"))
    h = hashlib.sha256()
    for file in files:
        h.update(
            file.relative_to(path).as_posix().encode()
            + b"\0"
            + hashlib.sha256(file.read_bytes()).digest()
        )
    return h.hexdigest()


def main():
    spec = json.loads(LOCK.read_text())
    if signature(BASE) != spec["sha256"]:
        raise SystemExit(
            "Frozen CM sources changed. Review and rebase the adapter first."
        )
    TARGET.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TARGET.parent) as tmp:
        cm = Path(tmp) / "cluster_manager"
        shutil.copytree(BASE, cm, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        # Apply only to the staged copy.
        subprocess.run(
            ["git", "apply", "--no-index", "--whitespace=nowarn", str(PATCH)],
            cwd=tmp,
            env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(TARGET.parent.resolve())),
            check=True,
        )
        if signature(cm) != spec["patched_sha256"]:
            raise SystemExit("Built CM does not match the pinned adapter.")
        if TARGET.exists():
            if signature(TARGET) != spec["patched_sha256"]:
                raise SystemExit(
                    "Local CM edits detected. Export your patch before rebuilding."
                )
        else:
            cm.rename(TARGET)
    print(TARGET)


if __name__ == "__main__":
    main()
