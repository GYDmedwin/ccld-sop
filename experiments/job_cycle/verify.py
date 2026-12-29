"""Run in a fresh folder or recheck an existing local CPU evidence directory."""

import argparse
import json
import logging
import os
from pathlib import Path
import runpy
import subprocess
import sys

from experiments.job_cycle.cases import CASES, DECLINED

TCP = {
    "reroute": ["0"],
    "available": ["112"],
    "protected": ["112", "--protect"],
    "late": ["112", "--late-reply"],
    "lost_save": ["112", "--lose-checkpoint"],
}


def run(root):
    from tools import replay_cm as r
    from experiments.job_cycle import archive, maintenance

    root.mkdir(parents=True)
    for name in (*CASES, *TCP):
        dest = str(root / name)
        if name in TCP:
            command = [
                "experiments.q32.local_execution",
                dest,
                "--delay-ms",
                *TCP[name],
            ]
        else:
            command = ["experiments.job_cycle.local", dest, name]
        with (root / f"{name}.log").open("x") as out:
            subprocess.run(
                [sys.executable, "-B", "-m", *command],
                cwd=r.ROOT,
                env=dict(os.environ, PYTHONPATH=str(r.ROOT)),
                stdout=out,
                stderr=subprocess.STDOUT,
                check=True,
            )
        print("checked", name, flush=True)
    maintenance.run(root / "maintenance")
    r.put(root / "archive.json", archive.verify())


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def complete(path):
    with path.open() as stream:
        for line in stream:
            # A terminated worker can have a partial final line.
            if line.endswith("\n"):
                yield json.loads(line)


def check_worker(path, rank, placement, expected):
    """Verify actual local work, communication, and separately emitted receipts."""
    pid = read(path / f"ready-{rank}.json")
    start = next(complete(path / f"events/{rank}.jsonl"))
    assert start["kind"] == "process_start" and start["pid"] == pid
    assert all(start[k] == placement[k] for k in ("job", "attempt", "epoch"))
    assert start["host"] == placement["hosts"][rank] and start["rank"] == rank
    stream = list(complete(path / f"worker-{rank}.jsonl"))
    assert all(s["rank"] == rank and s["worker_pid"] == pid for s in stream)
    (layout,) = [s for s in stream if s["event"] == "layout"]
    assert layout["host"] == start["host"]
    rows = [s for s in stream if s["event"] == "update"]
    transport = list(complete(path / f"collective-{rank}.jsonl"))
    steps = list(complete(path / "steps" / (start["instance"] + ".jsonl")))
    # The worker logs the sum, the update and the step receipt in that order.
    # A killed writer can stop between two of these writes.
    assert rows and len(steps) <= len(rows) <= len(transport) <= len(steps) + 1
    for offset, x in enumerate(rows):
        i = placement.get("checkpoint", 0) + offset + 1
        assert x["step"] == i and x["samples"] == i * 6
        assert x["indices"] == list(range(rank, 6, 2))
        assert x["losses"] == [expected[i]["losses"][j] for j in x["indices"]]
        assert (
            x["gradient"] == expected[i]["gradient"]
            and x["state"] == expected[i]["state"]
        )
        op = transport[offset]
        assert op["worker_pid"] == pid and op["seq"] == i and op["rank"] == rank
        assert op["comm"] == "tcp" and x["begin"] < op["start"] < x["mono"]
        assert op["lane"] == int(bool(placement.get("reroute")) and i >= 41)
        if offset < len(steps):
            step = steps[offset]
            assert all(
                step[k] == start[k]
                for k in ("job", "attempt", "epoch", "instance", "pid", "rank")
            )
            assert step["kind"] == "step_end" and step["skipped"] is False
            assert step["iteration"] == i and step["consumed_samples"] == x["samples"]
    final = path / f"done-{rank}.json"
    if final.exists() or rows[-1]["step"] == placement["updates"]:
        done = read(final)
        assert done["pid"] == pid and done["state"] == rows[-1]["state"]
        assert done["step"] == rows[-1]["step"]
        assert len(steps) == len(rows) == len(transport)
    return rows


def check_reports(initial, site, actions, help_rows):
    """Check actual deliveries, including asynchronous interleaving of the two streams."""
    pending = {"IMPACT": iter(actions), "HELP": iter(help_rows)}
    notices = 0
    for event in site:
        command = event["command"]
        if command.startswith(("SOP3:IMPACT:", "SOP3:HELP:")):
            _, channel, body = command.split(":", 2)
            row = next(pending[channel])
            assert all(row[k] == initial[k] for k in ("job", "attempt", "epoch"))
            keys = ("attempt", "epoch", "revision", "observed_ns")
            if channel == "IMPACT":
                keys += (
                    "operation",
                    "action",
                    "result",
                    "basis",
                    "common",
                    "performance",
                    "loss_bp",
                    "rail",
                    "check",
                )
            else:
                keys += ("ticket", "state", "reason", "common", "request")
                if row.get("progress", "unconfirmed") != "unconfirmed":
                    keys += ("progress",)
            assert body.split("/") == [
                str(row[k]) if row[k] is not None else "-" for k in keys
            ]
            assert command in event["advisory"].split()
        if event["notifications"] != notices:
            assert command.startswith("SOP3:IMPACT:") and row["result"] != "applied"
            assert event["recipient"] == int(initial["job"]) and event["notice"]
            notices += 1
            assert event["notifications"] == notices
    assert all(next(channel, None) is None for channel in pending.values())


def verify(root):
    # Reuse the existing scalar implementation. A shared bug in the baseline
    # and the other 14 runs must not certify a wrong gradient or sample order.
    scalar = (
        Path(__file__).resolve().parents[3] / "outputs/CCLD-Reserve/tests/reference.py"
    )
    expected = runpy.run_path(str(scalar))["reference"](shared=0, steps=160)
    reference = {i: (row["gradient"], row["state"]) for i, row in expected.items()}
    assert list(reference) == list(range(1, 161))
    results = []
    for case in (*CASES, *TCP):
        d = root / case
        result = read(d / "verification.json")
        site = lines(d / "site.jsonl") if (d / "site.jsonl").exists() else []
        actions = (
            lines(d / "job-impact.jsonl") if (d / "job-impact.jsonl").exists() else []
        )
        help_rows = (
            lines(d / "job-assistance.jsonl")
            if (d / "job-assistance.jsonl").exists()
            else []
        )
        kinds = [
            (
                row["command"].split(":")[1]
                if row["command"].startswith("SOP3:")
                else row["command"].split(":")[0].split(" ")[0]
            )
            for row in site
        ]
        assert not any(x["rc"] for x in site)
        assert kinds.count("NEED") == int(
            case in ("lost", "review", "ack_lost", "ack_missing") or case in DECLINED
        )
        assert kinds.count("REVIEW") == int(case == "review")
        assert kinds.count("ACK2") == int(
            case in ("lost", "review", "ack_lost", "available")
        )
        assert (site[-1]["notifications"] if site else 0) == result["notifications"]
        if help_rows:
            assert len(set(x["ticket"] for x in help_rows)) == 1
        count = 0
        original_last = []
        seen = [set(), set()]
        initial = read(d / "allocation.json")
        check_reports(initial, site, actions, help_rows)
        for path in [d] + ([d / "next"] if (d / "next").exists() else []):
            placement = read(path / "allocation.json")
            assert placement["epoch"] == int(path != d)
            assert all(
                placement[k] == initial[k] for k in ("job", "attempt", "updates")
            )
            if path != d:
                assert placement["request"] == actions[-1]["operation"]
                assert sorted(placement["hosts"]) == sorted(result["allocation"])
            for rank in range(2):
                rows = check_worker(path, rank, placement, expected)
                if path == d:
                    original_last.append(rows[-1]["step"])
                seen[rank].update(x["step"] for x in rows)
                count += len(rows)
        first = None
        loaded = None
        if (d / "next").exists():
            first = read(d / "next/proof-0.json")["step"]
            loaded = first - 1
            assert loaded == placement["checkpoint"]
            for rank in range(2):
                row = read(d / f"next/proof-{rank}.json")
                assert row["rank"] == rank and row["host"] == placement["hosts"][rank]
                assert row["pid"] == read(d / f"next/ready-{rank}.json")
                assert all(
                    row[k] == placement[k]
                    for k in ("job", "attempt", "epoch", "request")
                )
                assert (
                    row["step"] == first
                    and (row["gradient"], row["state"]) == reference[first]
                )
                assert row["request"] == actions[-1]["operation"]
                restored = lines(d / f"next/worker-{rank}.jsonl")[0]
                assert restored["event"] == "restored" and restored["step"] == loaded
                assert restored["state"] == reference[loaded][1]
            assert actions[-1]["common"] == first and actions[-1]["result"] == "resumed"
        if case == "unusable" or case in DECLINED:
            assert (
                not actions and not result["final"] and help_rows[-1]["state"] == "open"
            )
            if case in DECLINED:
                why = DECLINED[case]
                ticket = help_rows[-1]
                assert ticket["reason"] == "capacity_" + why
                assert result["mailbox"] == f"NO_CAPACITY:{ticket['request']}:why-{why}"
                assert read(d / "hold.json")["site_reason"] == why
                assert not any(k in kinds for k in ("merge", "admit", "ACK2"))
                assert any(t["mailbox"].startswith("OFFER:") for t in site) == (
                    case == "expired"
                )
        elif case == "lost_save":
            hold = read(d / "hold.json")
            assert hold["reason"] == "handover_interrupted"
            assert (
                hold["request"] == actions[-1]["operation"] == help_rows[-1]["request"]
            )
            assert actions[-1]["result"] == "unconfirmed" and not actions[-1]["common"]
            assert help_rows[-1]["state"] == "open" and not result["final"]
            assert not first and "return2" not in kinds and "reinspect2" not in kinds
            assert (
                result["mailbox"].startswith("DELIVERED:")
                and len(result["allocation"]) == 3
            )
            assert (d / "withheld.pt").is_file()
            for rank in range(2):
                old = read(d / f"done-{rank}.json")
                assert old["retired_by"] == hold["request"]
                assert old["step"] == original_last[rank] < 160
        else:
            assert result["final"] == 160 and result["state"] == reference[160][1]
            assert all(steps == set(reference) for steps in seen)
        if case in ("ack_lost", "ack_missing"):
            assert result["acknowledgement_attempts"] == 1 and len(actions) == 1
            if case == "ack_missing":
                assert help_rows[-1]["reason"] == "unconfirmed_completion"
                assert result["mailbox"].startswith("DELIVERED:")
            else:
                assert not help_rows and result["mailbox"].startswith("VERIFIED:")
        if case == "review":
            assert result["inspection"] == ["busy", "unknown", "QUARANTINED", "NORMAL"]
            assert help_rows[-1]["state"] == "withdrawn"
        if case == "inquiry":
            answers = result["answers"]
            assert not site and not actions and not help_rows
            assert all(
                a["allocation"] == "held" and a["use"] == "training" for a in answers
            )
            assert [a["progress"] for a in answers] == [
                "unconfirmed",
                "advanced",
                "unconfirmed",
            ]
            assert [a["common"] for a in answers[1:]] == [160, 160]
        prices = []
        delay = None
        if case in TCP:
            assert actions[0]["action"] == "reroute" and actions[0]["basis"] == 41
            assert any(x["result"] == "resumed" and x["common"] > 41 for x in actions)
            assert site[0]["guard"] == int(case == "protected")
            events = lines(d / "capacity.jsonl")
            prices = [
                (x["event"], x["common"])
                for x in events
                if x["event"] in ("ask", "move", "cancel", "refresh")
            ]
            if case == "available":
                assert kinds.count("return2") == 1 and kinds.index(
                    "ACK2"
                ) < kinds.index("return2") < kinds.index("reinspect2")
                assert first and first <= read(d / "done-0.json")["step"]
            if case == "late":
                delayed = read(d / "delayed.json")
                delay = {k: delayed[k] for k in ("delivered", "observed")}
                assert delay["delivered"] < 140 <= delay["observed"]
                assert not first and not help_rows and not (d / "retire.json").exists()
                assert all(x["action"] == "reroute" for x in actions)
                assert result["allocation"] == ["v0001", "v0002"]
                assert (
                    kinds.index("merge")
                    < kinds.index("return3")
                    < kinds.index("CANCEL")
                    < kinds.index("reinspect3")
                )
                assert kinds.count("return3") == 1
                assert site[kinds.index("return3")]["notes"][2].startswith(
                    "SOP2/SUSPECT/"
                )
                assert site[kinds.index("reinspect3")]["notes"][2].startswith(
                    "SOP2/READY/"
                )
                assert [x["request"] for x in events if x["event"] == "abandon"] == [
                    delayed["request"]
                ]
            if case == "protected":
                assert "MOVE" in kinds and "CANCEL" in kinds and not first
                assert [x["site_reason"] for x in events if x["event"] == "cancel"] == [
                    "cancelled"
                ]
                assert result["allocation"] == ["v0001", "v0002"]
                assert max(x[1] for x in prices if x[0] == "cancel") > min(
                    x[1] for x in prices if x[0] == "move"
                )
        results.append(
            dict(
                case=case,
                requests=kinds.count("NEED"),
                decisions=prices,
                delayed=delay,
                controller=kinds,
                operations=[
                    {
                        k: x[k]
                        for k in ("action", "result", "basis", "common", "performance")
                    }
                    for x in actions
                ],
                assistance=[(x["reason"], x["state"]) for x in help_rows],
                notifications=result["notifications"],
                verified_updates=count,
                last_recorded_by_original_rank=original_last,
                loaded=loaded,
                first=first,
                final=result["final"],
                allocation=result["allocation"],
                inspection=result.get("inspection", []),
                answers=result.get("answers", []),
            )
        )
    records = read(root / "archive.json")
    assert len(records) == 4
    return dict(
        source="Two CPU ranks, private TCP, controller handlers over synthetic allocations",
        model_and_optimizer=reference[160][1],
        training=results,
        maintenance=lines(root / "maintenance/review.jsonl"),
        archive=records,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--run", action="store_true")
    args = cli.parse_args()
    logging.disable(logging.INFO)
    root = args.root.resolve()
    if args.run:
        run(root)
    result = verify(root)
    if args.run:
        (root / "summary.json").write_text(json.dumps(result) + "\n")
    else:
        assert json.loads(json.dumps(result)) == read(root / "summary.json")
    print(
        "matched rank updates", sum(x["verified_updates"] for x in result["training"])
    )
