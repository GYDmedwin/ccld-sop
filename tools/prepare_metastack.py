"""Stage project-owned includes, or materialize a fresh private controller tree."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "adapters/metastack"
CONTROLLER = SRC / "controller"
SPEC = json.loads((SRC / "source.json").read_text())


def build(out):
    """Produce the same inputs for the private Linux build and the C fixture."""
    out.mkdir()
    for src in [CONTROLLER / "integration.patch", *CONTROLLER.glob("*.inc")]:
        shutil.copyfile(src, out / src.name)
    (out / "native.sha256").write_text(
        "".join(f"{v}  src/slurmctld/{k}\n" for k, v in SPEC["native"].items())
    )


def apply_patch(tree, *, check):
    flags = ["--check"] if check else []
    subprocess.run(
        ["git", "apply", "--no-index", *flags, str(CONTROLLER / "integration.patch")],
        cwd=tree,
        check=True,
    )


def prepare(source, out=None):
    """Read the upstream tree without modifying it. Never replace local edits."""
    source = source.resolve(strict=True)
    for name, expected in SPEC["native"].items():
        path = source / "src/slurmctld" / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"review upstream changes in {name} before rebasing")
    apply_patch(source, check=True)
    if out is None:
        return
    out = out.resolve()
    if out.is_relative_to(source):
        raise ValueError("choose a new directory outside the source tree")
    shutil.copytree(
        source,
        out,
        symlinks=True,
        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"),
    )
    apply_patch(out, check=False)
    for src in CONTROLLER.glob("*.inc"):
        dst = out / "src/slurmctld" / src.name
        with dst.open("xb") as f:
            f.write(src.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=ROOT.parent / "work/localref/meta"
    )
    parser.add_argument(
        "--out", type=Path, help="new tree, omitted for a read-only check"
    )
    args = parser.parse_args()
    prepare(args.source, args.out)
    print("MetaStack", SPEC["revision"], args.out or "verified")
