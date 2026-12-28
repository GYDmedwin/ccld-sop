"""The runtime prefix is held fixed while the allocation and site check change."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from experiments.role.semantic import SOURCES, decide, stage

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT.parent / "outputs"


def needs(*cases):
    return pytest.mark.skipif(
        not all((OUTPUT / SOURCES[case]).is_dir() for case in cases),
        reason="requires archived CM input traces",
    )


@needs("exit")
@pytest.mark.parametrize(
    "health,spares,action,target,minimum",
    [
        ("pass", [], "RESTART_SAME", ["v0001"], 0),
        ("pass", ["v0002"], "RESTART_SAME", ["v0001"], 0),
        ("unknown", ["v0002"], "WAIT", [], 0),
        ("fail", [], "WAIT", [], 1),
        ("fail", ["v0002"], "REPLACE", ["v0002"], 0),
    ],
)
def test_exit(health, spares, action, target, minimum):
    result = decide("exit", active=["v0001"], spares=spares, health=health)
    (exit_event,) = result["exits"]
    assert (exit_event["host"], exit_event["rank"], exit_event["code"]) == (
        "v0001",
        3,
        -9,
    )
    assert result["checkpoint"] == 8 and result["common_update"] == 10
    assert result["action"] == action
    assert result["target"] == target and result["rank_target"] == target * 8
    assert result["minimum"] == minimum and result["optional"] == 0
    if target:
        assert result["scope"] == "whole_job" and result["from_step"] == 8
    else:
        assert result["reason"] == (
            "no_authorized_spare" if minimum else "verify_original_hosts"
        )


@needs("exit")
def test_no_overlapping_allocations():
    with pytest.raises(ValueError, match="disjoint"):
        decide("exit", active=["v0001"], spares=["v0001"])


@needs("degraded")
def test_degraded_quote_is_not_a_grant():
    # Reverse lexical order so that a sorted list cannot stand in for rank placement.
    hosts = ["v0012", "v0007"]
    result = decide("degraded", active=hosts)
    assert result["action"] == "CONTINUE" and result["target"] == hosts
    assert result["transport"] == "frames_repaired" and result["training"] == "degraded"
    assert result["checkpoint"] == result["common_update"] == 89
    assert result["minimum"] == 0 and result["optional"] == 1
    assert result["source"] == hosts[1]
    assert result["saved_s"] == pytest.approx(10.524341493718872)
    assert result["conservative_saved_s"] == pytest.approx(-9.860031352340869)
    assert result["work"]["remaining"] == 448 and result["work"]["replay"] == 0


@needs("reroute")
def test_stable_reroute():
    result = decide("reroute", active=["v0001", "v0002"])
    assert result["action"] == "CONTINUE" and result["common_update"] == 96
    assert result["transport"] == "frames_repaired" and result["training"] == "stable"
    assert result["minimum"] == result["optional"] == 0 and result["work"] is None


@needs(*SOURCES)
def test_staged_prefix(tmp_path):
    stage(tmp_path)
    inputs = tmp_path / "role_inputs"
    for pattern in ("cm-*.json", "sealed.json", "switch-offer.json", "*.pt"):
        assert not list(inputs.rglob(pattern))
    degraded = inputs / "degraded"
    for path in degraded.glob("steps/*.jsonl"):
        assert (
            max(json.loads(row)["iteration"] for row in path.read_text().splitlines())
            == 89
        )
    for path in degraded.glob("transport-*.jsonl"):
        for line in path.read_text().splitlines():
            event = json.loads(line)
            assert event["event"] not in ("inject", "partial_write", "flush_seen")
            assert event["seq"] <= 32 * 89

    # Run outside of the checkout with only the standard Q3.1 kit dependencies.
    for package in ("adapters", "ccld_sop"):
        shutil.copytree(
            ROOT / package,
            tmp_path / package,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    paths = [tmp_path, ROOT / ".build", OUTPUT / "CCLD-Runtime/cc-runtime"]
    script = """
import json, logging
logging.disable(logging.INFO)
from semantic import decide
print(json.dumps([decide('exit', ['h1'], ['h2'], 'fail'),
                  decide('degraded', ['h2', 'h1']),
                  decide('reroute', ['h2', 'h1'])]))
"""
    remote = subprocess.check_output(
        [sys.executable, "-B", "-c", script],
        cwd=tmp_path,
        text=True,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths))),
    )
    assert json.loads(remote) == [
        decide("exit", ["h1"], ["h2"], "fail"),
        decide("degraded", ["h2", "h1"]),
        decide("reroute", ["h2", "h1"]),
    ]


@needs("exit", "degraded")
def test_visible_files_with_same_save_notification():
    for case, hosts in (("exit", ["v0001"]), ("degraded", ["v0001", "v0002"])):
        visible, missing = (decide(case, hosts, expose_files=b) for b in (True, False))
        for key in ("common_update", "exits", "transport", "minimum"):
            assert visible[key] == missing[key]
        assert visible["checkpoint"] is not None and missing["checkpoint"] is None
        if case == "exit":
            assert visible["action"] == "RESTART_SAME"
            assert (missing["action"], missing["reason"]) == (
                "WAIT",
                "no_recovery_point",
            )
        else:
            assert visible["action"] == missing["action"] == "CONTINUE"
            assert (visible["optional"], missing["optional"]) == (1, 0)
