"""Private two-process launcher. The next generation loads a real checkpoint."""

import json, os, re, sys, time, subprocess as sp
from pathlib import Path
from cluster_manager.runtime.sop import atomic_json as emit


def get(path):
    return json.loads(path.read_text())


def retirement(path, current, step):
    """A file's existence alone cannot retire a training generation."""
    if not path.is_file():
        return None
    try:
        cmd = get(path)
    except (FileNotFoundError, ValueError):
        return None
    if (
        isinstance(cmd, dict)
        and cmd.get("job") == current["job"]
        and cmd.get("attempt") == current["attempt"]
        and type(cmd.get("epoch")) is int
        and cmd["epoch"] == current["epoch"] + 1
        and isinstance(cmd.get("request"), str)
        and re.fullmatch("[0-9a-f]{16}", cmd["request"])
        and type(cmd.get("checkpoint")) is int
        and 0 < cmd["checkpoint"] <= step
        and isinstance(cmd.get("hosts"), list)
        and all(isinstance(h, str) and h for h in cmd["hosts"])
        and len(set(cmd["hosts"])) == len(cmd["hosts"]) == len(current["hosts"])
    ):
        # The managed pair already has an exclusive claim. A second ticket
        # for the same epoch is not that claim. The direct-launch control
        # arm uses the same pair without a manager or a managed claim.
        if (path.parent / "manager.json").exists():
            try:
                plan = get(path.parent / f'handover-{cmd["request"]}.json')
            except (OSError, ValueError):
                return None
            expected = dict(
                job=current["job"],
                attempt=current["attempt"],
                epoch=current["epoch"],
                original=current["hosts"],
                target=cmd["hosts"],
                request=cmd["request"],
                action="REPLACE",
                from_step=cmd["checkpoint"],
            )
            if not isinstance(plan, dict) or any(
                plan.get(k) != v for k, v in expected.items()
            ):
                return None
        return cmd["request"]
    return None


def spawn(folder):
    for name in ("events", "steps"):
        (folder / name).mkdir(exist_ok=True)
    procs = []
    for rank in range(2):
        with (folder / f"process-{rank}.log").open("x") as f:
            procs.append(
                sp.Popen(
                    [sys.executable, "-u", "-B", "/ft/tests/train.py", str(rank)],
                    stdout=f,
                    stderr=sp.STDOUT,
                    env=dict(os.environ, DEST=str(folder)),
                )
            )
    return procs


def wait(folder, procs, prefix):
    end = time.monotonic() + 30
    paths = [folder / f"{prefix}-{r}.json" for r in range(2)]
    while not all(p.is_file() for p in paths):
        if any(p.poll() not in (None, 0) for p in procs) or time.monotonic() > end:
            raise RuntimeError(f"worker missed {prefix}")
        time.sleep(0.015)
    return [get(p) for p in paths]


def joined(folder, procs):
    for p in procs:
        if p.wait(92):
            raise RuntimeError("worker failed")
    d = wait(folder, procs, "done")
    if len({(x["step"], x["state"]) for x in d}) != 1:
        raise ValueError("old group disagrees")
    return d


def launch_new(folder, activation, total):
    d = folder / "next"
    d.mkdir()
    emit(d / "allocation.json", dict(activation, updates=total))
    emit(d / "window.json", get(folder / "window.json"))
    return spawn(d)
