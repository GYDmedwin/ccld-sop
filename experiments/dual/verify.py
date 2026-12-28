"""Offline, read-only audit of the virtual cluster trial against the archived sources."""

import hashlib
from pathlib import Path
import sys
import tarfile
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.dual.package import ARCHIVE, customize
from experiments.dual.score import score
from experiments.q31.package import package
from tools import prepare_cm


def hashes(path):
    with tarfile.open(path, "r:gz") as t:
        digests = {}
        for line in t.extractfile("kit.sha256").read().decode().splitlines():
            digest, name = line.split("  ", 1)
            assert name not in digests
            assert (
                hashlib.sha256(t.extractfile(name).read()).hexdigest() == digest
            ), name
            digests[name] = digest
        return digests


def check_sources(folder):
    out = folder / "run/result"
    digests = hashes(folder / "source.tgz")
    checks = (out / "source-check.txt").read_text().splitlines()
    assert checks == [name + ": OK" for name in digests]
    # Rebuild the pre-cover CM and controller in isolation, including the exact
    # evidence prefix, harness and the optional competition probe.
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        bundle = dest / "rebuilt.tgz"
        with patch.object(prepare_cm, "TARGET", dest / ".build/cluster_manager"):
            package(
                bundle,
                customize=lambda kit: customize(kit, probe="queue_probe.py" in digests),
                next_ready=True,
                priority=True,
                dual=True,
                cover=False,
                driver_dispatch=True,
            )
        current = hashes(bundle)
        assert current == digests, sorted(
            k
            for k in current.keys() | digests.keys()
            if current.get(k) != digests.get(k)
        )
    assert (folder / "run/outer.exit").read_text().strip() == "0"
    assert "RESERVE_OK" in (folder / "run/control.log").read_text()
    accounting = (folder / "run/accounting.txt").read_text()
    assert accounting.startswith("COMPLETED|") and "gres/dcu" not in accounting
    print("Source files verified:", len(digests))


def verify(folder):
    check_sources(folder)
    check_sources(folder / "repeat")
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        for source in ("run", "repeat"):
            (dest / source).symlink_to(
                folder.resolve() / source, target_is_directory=True
            )
        score(dest)
        for name in (
            "pairs.csv",
            "trials.csv",
            "summary.json",
            "sensitivity.csv",
            "repeat.csv",
        ):
            assert (folder / name).read_bytes() == (dest / name).read_bytes(), name


if __name__ == "__main__":
    verify(ARCHIVE.parent / "CCLD-Dual")
