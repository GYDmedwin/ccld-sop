"""Parser tests only. No fixture is a new managed training execution."""

from dataclasses import asdict, replace
import json
from pathlib import Path

import pytest

from experiments.hybrid_grant import audit, verify_managed as managed
from experiments.hybrid_grant.controller import Client
from experiments.one_side.verify import lines, load, one
from ccld_sop.opportunity import Work
from ccld_sop.capacity import Request


def test_price_wire_format(monkeypatch):
    client = object.__new__(Client)
    monkeypatch.setattr(client, "_rpc", lambda *args: args)
    work = Work(89, 800, 0, 41000, 156000, 45000)
    req = Request("1", "job.step", 0, "1234567890abcdef", 89, 0, 1, ("v0001", "v0002"))
    single = client.move(req, "v0002", work, 30000)[3]
    assert single == dict(
        update=89,
        remaining=800,
        replay=0,
        fast_us=41000,
        stay_us=156000,
        pause_ms=45000,
    )
    assert Work(**single) == work
    dual = replace(
        work, typical_fast_us=40000, typical_stay_us=157000, typical_pause_ms=0
    )
    assert client.move(req, "v0002", dual, 30000)[3] == asdict(dual)


def test_checked_parent():
    record = "PARENT 42 rg_train nodes[01-03]\n"
    end = "PARENT_STILL_RUNNING\n"
    assert audit.checked_parent(record * 2 + end, "42") == "rg_train"
    for log in (
        record * 2,
        record + record.replace("rg_train", "test") + end,
        record + record.replace("42", "33") + end,
        record.replace("rg_train", "other") * 2 + end,
    ):
        with pytest.raises(AssertionError):
            audit.checked_parent(log, "42")


def test_autonomous_choice():
    plan = dict(action="CONTINUE", mode="managed")
    sealed = dict(plan=plan, benefit=dict(remaining_tokens=256 * 512))
    exp = dict(event="experiment", remaining=256, policy_budget=256, arm="managed")
    choice = dict(event="cm_choice", **sealed)
    assert managed._choice([exp, choice], sealed) == (exp, plan)
    for invalid in (dict(arm="stay"), dict(arm="truncate"), dict(policy_budget=800)):
        with pytest.raises(AssertionError):
            managed._choice([dict(exp, **invalid), choice], sealed)
    with pytest.raises(AssertionError):
        managed._choice([exp, choice, dict(event="veto")], sealed)
    plan["mode"] = "plan_only"
    with pytest.raises(AssertionError, match="no managed"):
        managed._choice([exp, choice], sealed)


ARCHIVE = Path(__file__).resolve().parents[2] / "outputs/CCLD-MoveValue/runs"
requires_logs = pytest.mark.skipif(
    not all((ARCHIVE / name).is_dir() for name in ("a256", "a800")),
    reason="optional historical worker traces",
)


@requires_logs
def test_historical_control_order_and_managed_rejection():
    folder = ARCHIVE / "a800"
    report = audit.audit(folder)
    assert audit.verify_control(folder, report)["rechecked"] == report["hosts"][1]
    audit.verify_outer(folder, report)
    for name in ("a256", "a800"):
        with pytest.raises(AssertionError, match="no managed"):
            managed.verify(ARCHIVE / name)


def _mock_publication(monkeypatch, folder):
    """Model only the new log schema in memory. Never rewrite a run on disk."""
    root = folder / "result/node-0"
    old = root / "auto1"
    chain = lines(root / "chain.jsonl")
    rpc = lines(root / "slurm/rpc.jsonl")
    cap = lines(old / "capacity.jsonl")
    sealed = load(old / "sealed.json")
    status = load(old / "cm-status.json")
    plan = dict(sealed["plan"], mode="managed")
    sealed["plan"] = status["decision"] = one(chain, "cm_choice")["plan"] = plan
    exp = one(chain, "experiment")
    exp["arm"] = "managed"
    if plan["action"] == "CONTINUE":
        one(chain, "continued")["plan"] = plan
        chain = [e for e in chain if not e["event"].startswith("comparison_")]
        rpc = [x for x in rpc if x["op"] not in ("move", "status", "cancel")]
    else:
        one(chain, "cm_choice")["mono"] = one(cap, "activate")["mono"] + 1
    config = f'CONFIG {exp["remaining"]} '
    replacements = {
        folder
        / "job.log": (folder / "job.log")
        .read_text()
        .replace(config + "auto", config + "managed"),
        old / "cm-plan.json": json.dumps(plan),
        old / "cm-status.json": json.dumps(status),
        old / "sealed.json": json.dumps(sealed),
        root / "chain.jsonl": "\n".join(map(json.dumps, chain)),
        root / "slurm/rpc.jsonl": "\n".join(map(json.dumps, rpc)),
    }
    original = Path.read_text

    def read(path, *args, **kwargs):
        if path in replacements:
            return replacements[path]
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    return chain, cap, rpc, sealed


@requires_logs
def test_continue_parser(monkeypatch):
    folder = ARCHIVE / "a256"
    _mock_publication(monkeypatch, folder)
    parsed = managed.verify(folder)
    assert parsed["action"] == "CONTINUE" and parsed["activation"] is None
    assert parsed["final"] == 345 and parsed["forecast"]["cm_verdict"] == "too_late"


@requires_logs
def test_handoff_parser_and_invalid_receipts(monkeypatch):
    folder = ARCHIVE / "a800"
    chain, cap, rpc, sealed = _mock_publication(monkeypatch, folder)
    parsed = managed.verify(folder)
    assert parsed["action"] == "REPLACE"
    assert parsed["activation"]["request"] == parsed["request"]
    assert parsed["first"] == 90 and parsed["matching_saved_and_loaded"] == 16
    old = folder / "result/node-0/auto1"
    for item, key, value in (
        (one(cap, "activate")["plan"], "request", "stale"),
        (one(cap, "resumed"), "mono", one(chain, "common")["mono"] - 1),
        (one(cap, "verified"), "mono", one(cap, "release")["mono"] + 1),
        (one(cap, "release"), "node", parsed["restored"][1]),
    ):
        with monkeypatch.context() as patch:
            patch.setitem(item, key, value)
            with pytest.raises(AssertionError):
                managed._handoff(old, sealed, chain, cap, rpc, parsed)
