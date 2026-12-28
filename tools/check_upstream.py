"""Test the frozen upstream suites against the staged, patched controller."""

from pathlib import Path
import shutil, os, subprocess, sys, tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "outputs" / "CCLD-Runtime"
with tempfile.TemporaryDirectory() as stage:
    path = Path(stage) / "CCLD-Runtime"
    path.mkdir()
    for f in ("tests", "pytest.ini", "replay.py"):
        if (SOURCE / f).is_file():
            shutil.copyfile(SOURCE / f, path / f)
        else:
            shutil.copytree(SOURCE / f, path / f)
    for folder in ("CCLD-Duel", "CCLD-Reserve", "CCLD-Q1"):
        (path.parent / folder).symlink_to(
            SOURCE.parent / folder, target_is_directory=True
        )
    (path / "cc-runtime").symlink_to(SOURCE / "cc-runtime", target_is_directory=True)
    cm = path / "hcu-training-reliability"
    shutil.copytree(
        SOURCE / "hcu-training-reliability",
        cm,
        ignore=shutil.ignore_patterns("cluster_manager", "__pycache__"),
    )
    shutil.copytree(ROOT / ".build/cluster_manager", cm / "cluster_manager")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT))
    env.pop("CCLD_SOP_Q2", None)
    env.pop("CCLD_SOP_DIR", None)
    subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-rs", "--tb=short"],
        env=env,
        cwd=path,
        check=True,
    )
