"""Check the real CPU worker and checkpoint boundary independent of Slurm."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT.parent / "outputs/CCLD-Runtime/runtime"
pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None or not (RUNTIME / "kernel.py").is_file(),
    reason="requires PyTorch and the CCLD CPU kernel archive",
)


@pytest.mark.parametrize(
    "name,host,previous,replayed",
    [
        ("x", "v0001", 10, ["8", "9", "10"]),
        ("y", "v0002", 0, []),
        ("y", None, 0, []),
        ("z", "v0004,v0005", 1, ["1"]),
    ],
)
def test_worker(tmp_path, name, host, previous, replayed):
    worker = ROOT / "experiments/role/worker.py"
    paths = [str(RUNTIME), *os.environ.get("PYTHONPATH", "").split(os.pathsep)]
    env = dict(os.environ, OUT=str(tmp_path), PYTHONPATH=os.pathsep.join(paths))
    process = subprocess.Popen([sys.executable, "-B", str(worker), name], env=env)
    try:
        ready = tmp_path / f"ready-{name}.json"
        deadline = time.monotonic() + 90
        while not ready.exists():
            assert process.poll() is None and time.monotonic() < deadline
            time.sleep(0.01)
        meta = json.loads(ready.read_text())
        assert meta["previous"] == previous and meta["unit_us"] > 0
        assert list(meta["expected"]) == replayed
        start = time.monotonic_ns()
        interval = max(300_000_000, 12_000 * meta["unit_us"])
        end = start + interval if host else start - 1
        tmp = tmp_path / "go.tmp"
        tmp.write_text(json.dumps(dict(host=host, end_ns=end)))
        tmp.replace(tmp_path / f"go-{name}.json")
        assert process.wait(timeout=15 + interval / 1e9) == 0
        result = json.loads((tmp_path / f"done-{name}.json").read_text())
        assert result["host"] == host and result["previous"] == previous
        assert result["replayed"] == meta["expected"]
        assert result["samples"] == result["updates"] * 6
        if host:
            assert result["updates"] > 0 and result["state"]
            assert start <= result["first_ns"] <= result["last_ns"] <= end
        else:
            assert result["updates"] == 0 and result["state"] is None
            assert result["first_ns"] is result["last_ns"] is None
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)
