"""Create an isolated paired intervention from the exact E0 forward kit."""

import argparse
import hashlib
from pathlib import Path
import tarfile
from experiments.q31.package import change
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent / "outputs/CCLD-E0/forward/inputs.tgz"
DIGEST = "c0208deb42870d8c7a1a3c22afc4a04742881a59dd869d8b6cb3fa5413f3079a"
ORDERS = {1: ("fA1", "pD1", "fD1", "pA1"), 2: ("pA2", "fD2", "pD2", "fA2")}


def package(path, block):
    assert hashlib.sha256(BASE.read_bytes()).hexdigest() == DIGEST
    with TemporaryDirectory() as tmp:
        t = Path(tmp)
        with tarfile.open(BASE) as src:
            src.extractall(t, filter="data")
        change(
            t / "cluster/isolated.sh",
            "trials=(calibrate local joint live)",
            "trials=(calibrate " + " ".join(ORDERS[block]) + ")",
        )
        change(t / "cluster/inner.sh", "waves=(w0 w1 w2)", "waves=(w0)")
        config = t / "cluster/config.py"
        change(config, 'ARMS = ("local", "joint", "live")', f"ARMS = {ORDERS[block]!r}")
        change(config, "d=[1900, 24]", "d=[1900, 80]")
        change(config, 'int(name in ("local", "joint"))', "int(name in ARMS)")
        change(
            t / "tests/workloads.py",
            'engine="tcp",',
            'engine="tcp",\n            withhold=__import__("os").environ["E0_ARM"].startswith("p"),',
        )
        change(
            t / "tests/train.py",
            'directory = root / "checkpoints" /',
            """publish = not (init.get("withhold") and 72 < i < 168)
        directory = root / ("checkpoints" if publish else "unpublished") /""",
        )
        change(
            t / "tests/train.py",
            'atomic_json(root / "saved.json", i)',
            """atomic_json(root / ("saved.json" if publish else "unpublished.json"), i)""",
        )
        change(
            t / "metastack/joint.inc",
            "bool take_move=local ? (choice && (!b || choice->created<submitted)) : best>ordinary;",
            """bool take_move=best>ordinary;
        if (choice && b) {
            const char *arm = getenv("E0_ARM");
            xassert(arm && (arm[1]=='A' || arm[1]=='D'));
            take_move=(arm[1]=='A');
        }""",
        )
        with tarfile.open(path, "x:gz") as out:
            manifest = []
            for f in sorted(t.rglob("*")):
                if not f.is_file() or f.name == "kit.sha256":
                    continue
                name = f.relative_to(t).as_posix()
                manifest.append(
                    f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {name}\n"
                )
                out.add(f, arcname=name, recursive=False)
            (t / "kit.sha256").write_text("".join(manifest))
            out.add(t / "kit.sha256", arcname="kit.sha256")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("block", type=int, choices=tuple(ORDERS))
    a = parser.parse_args()
    package(a.path, a.block)
