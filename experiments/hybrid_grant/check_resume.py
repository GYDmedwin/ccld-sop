"""Replay *only* the resumed communication observer against the first live run."""

import json, shutil, subprocess, sys, tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent / "outputs/CCLD-HybridGrant"
HERE = Path(__file__).resolve().parent


def validate(run):
    from experiments.one_side.boundary import BoundaryHealth

    health = BoundaryHealth()
    groups = set()
    for i in range(16):
        for kind in ("worker", "transport", "collective"):
            for line in (run / f"{kind}-{i}.jsonl").read_text().splitlines():
                health.add(kind, json.loads(line))
        for axis, members in health.layouts[i]["groups"].items():
            groups.add((axis.upper(), tuple(members)))
    steps = SimpleNamespace(issue=None, expected_load=89, updated=90)
    view = SimpleNamespace(
        world=16,
        groups=groups,
        steps=steps,
        loaded=89,
        exits=[],
        instances=health.layouts,
    )
    assert health.assess(view)["transport"] == "no_repair_observed"
    assert health.assess(view)["performance"] == "insufficient"
    steps.updated = 157
    observed = health.assess(view)
    assert observed["performance"] == "observed"
    assert [(w["first"], w["last"]) for w in observed["windows"]] == [
        (126, 141),
        (142, 157),
    ]
    for loaded in (None, 88, 90):
        view.loaded = loaded
        assert health.assess(view)["transport"] == "unconfirmed"
    view.loaded = 89
    missing = health.updates[4].pop(91)
    assert health.assess(view)["transport"] == "unconfirmed"
    health.updates[4][91] = missing
    key = next(
        k
        for k, op in health.ops[4].items()
        if health.updates[4][126]["begin"]
        <= op["start"]
        <= health.updates[4][126]["mono"]
    )
    op = health.ops[4].pop(key)
    assert health.assess(view)["performance"] == "insufficient"
    health.ops[4][key] = op
    assert health.assess(view) == observed
    print("Validated restart offset, missing steps, wrong load and unpaired DP timing")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    with tempfile.TemporaryDirectory() as t:
        cm = Path(t) / "cluster_manager"
        shutil.copytree(ROOT / ".build/cluster_manager", cm)
        subprocess.run(
            ["git", "apply", "--no-index", str(HERE / "resume.patch")],
            cwd=t,
            check=True,
        )
        sys.path[:0] = [t, str(ROOT)]
        validate(DATA / "first/result/node-0/resume1")
