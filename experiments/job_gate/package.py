"""Build a two-node Megatron kit. No scheduling or remote operations."""

import hashlib
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory

from experiments.q31.package import ROOT, copy
from tools import prepare_cm

HERE = Path(__file__).resolve().parent


def build(target, *, flight=False):
    prepare_cm.main()
    archive = ROOT.parent / "outputs"
    ib = archive / "CCLD-RDMA-Balance/experiment"
    with TemporaryDirectory() as tmp:
        kit = Path(tmp)
        copy(prepare_cm.TARGET, kit / "hcu-training-reliability/cluster_manager")
        copy(archive / "CCLD-Runtime/cc-runtime", kit / "cc-runtime")
        for name in ("adapters", "ccld_sop"):
            copy(ROOT / name, kit / name)
        for name in ("include", "native"):
            copy(ib / name, kit / name)
        for name in ("native_abi.h", "checkpoint.py"):
            shutil.copyfile(ib / name, kit / name)
        for name in (
            "runner.py",
            "train.py",
            "boundary.py",
            "live.py",
            "decision.py",
            "net.cpp",
            "rdma_observer.h",
            "LICENSE.txt",
            "env.sh",
        ):
            shutil.copyfile(HERE.parent / "one_side" / name, kit / name)
        for name in ("reuse.sh", "step.sh"):
            shutil.copyfile(HERE / name, kit / name)
        if flight:
            shutil.copyfile(HERE / "dispatch.py", kit / "dispatch.py")
            for name in ("flight.h", "receiver.h"):
                shutil.copyfile(HERE.parent / "one_side" / name, kit / name)
        manifest = "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(kit)}\n"
            for p in sorted(kit.rglob("*"))
            if p.is_file()
        )
        (kit / "inputs.sha256").write_text(manifest)
        with tarfile.open(target, "x:gz", format=tarfile.GNU_FORMAT) as out:
            for item in sorted(kit.iterdir()):
                out.add(item, arcname=item.name)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("target", type=Path)
    ap.add_argument("--flight", action="store_true")
    args = ap.parse_args()
    build(args.target, flight=args.flight)
