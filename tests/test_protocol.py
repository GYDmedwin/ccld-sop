"""Evidence for one claim must not silently discharge a different claim."""

from copy import deepcopy

import pytest

from experiments.protocol.verify import (
    OUT,
    archive,
    handover,
    native,
    operation,
    restart_progress,
    rows,
    summarize,
)


@pytest.fixture(scope="module")
def decisions():
    return archive()


def test_completion_can_diverge(decisions):
    summary = summarize(decisions)
    assert summary["waves"] == 47 and summary["operations"] == 138
    assert summary["progress"] == dict(public=79, private=12, shrink=1, move=43)
    assert summary["refill_without_progress"] == 1
    assert summary["moves_verified_before_new_progress"] == 43
    assert summary["moves_source_returned_before_new_progress"] == 42
    held = [r for r in decisions if r["hold_ms"] is not None]
    assert len(held) == 2
    assert all(r["native_end"] == "COMPLETED" and r["resumed_ms"] is None for r in held)
    assert {r["node"] for r in held} == {None, "v0010"}
    stopped = next(r for r in decisions if r["path"] == "withdrawn")
    assert stopped["outcome"] == "continued" and stopped["activate_ms"] is None


def test_restart_replays_before_net_progress():
    assert restart_progress() == dict(
        old=10, loaded=8, first=9, local_log=12, beyond=11
    )


def test_bad_request_cannot_settle_a_different_handoff():
    d = OUT / "CCLD-Q3-Joint/result/live/w2"
    control = (d / "controller.log").read_text()
    events = rows(d / "events.jsonl")
    origin = events[1]["mono"]
    record = operation(d / "c", "11", origin, control, events)
    token = record["request"]
    original = f"refill job=11 request={token}"
    assert control.count(original) == 1
    with pytest.raises(AssertionError):
        operation(
            d / "c", "11", origin, control.replace(original, original + "a"), events
        )
    stale = deepcopy(events)
    (check,) = [
        e
        for e in stale
        if e["event"] == "check"
        and e["node"] == "v0010"
        and e["mono"] < origin + record["refill_ms"] * 1_000_000
    ]
    check["mono"] = origin
    with pytest.raises(ValueError):
        operation(d / "c", "11", origin, control, stale)


def test_native_receivers():
    serial, late, fail, review, move = native()
    assert not move["late_claim_admitted"] and move["old_rejected"]
    assert move["gain_after_duplicate"] == 148
    for tagged in (late, fail, review):
        assert serial["observed_return_ms"] == tagged["observed_return_ms"] == 750
        assert tagged["open_after_late"] == 1 and not tagged["late_accepted"]
        assert tagged["current_accepted"] and tagged["open_final"] == 0
        assert tagged["final"] == "READY"


def test_single_consumer_replay():
    cases = handover.run()["cases"]
    for name, outcome in cases.items():
        assert bool(outcome["blocked"]) == (name != "normal")
        assert outcome["restart"] == int(
            name in ("normal", "after_hold", "after_success")
        )
        assert (
            outcome["ack"]
            == outcome["release"]
            == int(name in ("normal", "after_success"))
        )


def test_packaged_inspector_with_controller(tmp_path, monkeypatch):
    """Drive the C receiver with the packaged sender, substituting only scontrol."""
    import runpy
    import subprocess
    import sys
    import tarfile
    from types import SimpleNamespace
    from experiments.q31.package import package
    from experiments.q32.package import extend
    from tools.controller_fixture import compile_controller

    kit = tmp_path / "kit.tgz"
    package(kit, customize=lambda d: extend(d, ["move"]))
    sender = tmp_path / "inventory.py"
    with tarfile.open(kit) as t:
        sender.write_bytes(t.extractfile("cluster/inventory.py").read())
        assert b"RESULT:" in t.extractfile("metastack/ccld_async.inc").read()
        assert b"inspection.report(" in t.extractfile("tests/workloads.py").read()
    exe = compile_controller(tmp_path, "protocol")
    with subprocess.Popen(
        [exe, "inspector"], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as controller:
        comment = None

        def run(*args):
            nonlocal comment
            if "update" in args:
                controller.stdin.write(args[-1].removeprefix("Comment=") + "\n")
                controller.stdin.flush()
                code, comment = controller.stdout.readline().split()
                if code != "0":
                    raise ValueError("controller rejected report")
            return dict(Comment=comment)

        monkeypatch.setitem(
            sys.modules, "expand", SimpleNamespace(run=run, fields=dict)
        )
        inspector = runpy.run_path(str(sender))
        old = inspector["check"]("v0001")
        assert old.report("FAIL") == "SOP2/QUARANTINED/0"
        new = inspector["check"]("v0001")
        assert old.generation != new.generation
        new.report("REVIEW:750")
        for signal in ("PASS", "FAIL", "REVIEW:1"):
            with pytest.raises(ValueError, match="rejected"):
                old.report(signal)
        assert new.report("PASS") == "SOP2/READY/0"
        controller.stdin.close()
        assert controller.wait(timeout=5) == 0
