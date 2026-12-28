import json
import os
import sys
from types import SimpleNamespace

import pytest

from experiments.direct.retry import checkpoint, confirms, main


def _save(root, step, data):
    path = root / "checkpoints" / f"iter_{step:07d}" / "model.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(data)


def test_saved_marker_is_not_a_readable_file(tmp_path):
    _save(tmp_path, 16, b"")
    _save(tmp_path, 24, b"partial")
    assert checkpoint(tmp_path, "latest", 16) == 16
    assert checkpoint(tmp_path, "usable", 16) is None
    _save(tmp_path, 8, b"previous")
    assert checkpoint(tmp_path, "usable", 16) == 8
    assert checkpoint(tmp_path, "confirm", 16) == 8
    assert checkpoint(tmp_path, "confirm", None) is None
    assert checkpoint(tmp_path, "plain", 16) is None


def _proof(plan, rank, pid):
    return dict(
        plan,
        rank=rank,
        pid=pid,
        host=plan["hosts"][rank],
        step=plan["checkpoint"] + 1,
        state="hash",
        gradient="grad",
    )


def test_confirm_requires_current_group_and_agreement():
    plan = dict(
        job="1",
        attempt="a",
        epoch=1,
        request="t",
        hosts=["node-a", "node-b"],
        checkpoint=8,
    )
    one, two = _proof(plan, 0, 100), _proof(plan, 1, 101)
    pids = [100, 101]
    assert confirms([one, two], plan, pids)
    assert not confirms([one], plan, pids)
    assert not confirms([one, one], plan, pids)
    for key, val in dict(
        job="2",
        attempt="old",
        epoch=0,
        request="old",
        rank=0,
        pid=88,
        host="node-a",
        step=8,
        state="bad",
        gradient="bad",
    ).items():
        assert not confirms([one, dict(two, **{key: val})], plan, pids)


@pytest.mark.parametrize(
    "arm,missing,early,rc,loaded,basis",
    [
        ("plain", False, False, 20, None, None),
        ("latest", False, False, 0, 16, "spawn"),
        ("latest", True, False, 22, 16, "spawn"),
        ("usable", True, False, 0, 8, "spawn"),
        ("usable", False, True, 22, 16, "spawn"),
        ("confirm", False, True, 22, 16, None),
        ("confirm", True, False, 0, 8, "proof"),
    ],
)
def test_exit_and_declaration_are_separate(
    tmp_path, monkeypatch, arm, missing, early, rc, loaded, basis
):
    root = tmp_path / "a"
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLURM_JOB_NODELIST", "v[0001-0002]")
    monkeypatch.setenv("CCLD_LOOPBACK_ONLY", "1")
    monkeypatch.setattr(os, "uname", lambda: SimpleNamespace(nodename="pilotfe"))

    def emit(path, row):
        path.write_text(json.dumps(row))

    emit(
        root / "allocation.json",
        dict(job="1", attempt="try", epoch=0, hosts=["v0001", "v0002"], updates=28),
    )
    emit(root / "saved.json", 16)
    _save(root, 8, b"previous")
    if not missing:
        _save(root, 16, b"published")

    def child(pid, code):
        return SimpleNamespace(
            pid=pid, returncode=code, poll=lambda: code, wait=lambda timeout: code
        )

    def restart(folder, plan, total):
        assert plan["checkpoint"] == loaded and plan["epoch"] == 1
        d = folder / "next"
        d.mkdir()
        if early or (missing and loaded == 16):
            return [child(101, 1), child(102, 48)]
        for rank in range(2):
            emit(d / f"proof-{rank}.json", _proof(plan, rank, 101 + rank))
        return [child(101, 0), child(102, 0)]

    monkeypatch.setitem(
        sys.modules,
        "pair",
        SimpleNamespace(
            get=lambda p: json.loads(p.read_text()),
            spawn=lambda folder: [child(11, 1), child(12, 47)],
            launch_new=restart,
            joined=lambda folder, procs: [dict(step=28, state="last")] * 2,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "neutral",
        SimpleNamespace(
            identities=lambda: dict(job="1", comm="slurmstepd"), atomic_json=emit
        ),
    )
    assert main(arm) == rc
    events = list(map(json.loads, (root / "retry.jsonl").read_text().splitlines()))
    assert events[0]["codes"] == [1, 47] and events[0]["epoch"] == 0
    assert [e["basis"] for e in events if e["event"] == "declared"] == (
        [basis] if basis else []
    )
    assert events[-1]["event"] == ("failed" if rc else "complete")
