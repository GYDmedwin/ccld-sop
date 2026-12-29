"""Join actual Slurm state, training receipts and the site ledger. Standard library only."""

import argparse
import hashlib
import json
from pathlib import Path
import re


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def resource(run, original=False):
    assert (run / "accounting.txt").read_text().startswith("COMPLETED|")
    assert int((run / "outer.exit").read_text()) == 0
    root = run / "result/overlap"
    assert (root / "limits").read_text().split() == ["2", "1", "adaptive"]
    log = (root / "controller.log").read_text()
    events = rows(root / "events.jsonl")
    snaps = {x["phase"]: x for x in events if x["event"] == "snapshot"}
    (demand,) = [x for x in events if x["event"] == "demand"]
    (receipt,) = [x["grant"] for x in events if x["event"] == "receipt"]
    assert receipt["request"] == demand["request"] and receipt["status"] == "DELIVERED"
    assert sorted(receipt["allocation"]) == ["v0003", "v0004", "v0005"]
    assert all(v == "gpu:8" for v in receipt["gres"].values())
    first, last = snaps["before"], snaps["after"]
    for node in ["v0003", "v0006"]:
        assert (
            first["nodes"][node]
            == last["nodes"][node]
            == ["IDLE", "gpu:0", "SOP2/READY/0"]
        )
    assert len(last["nodes"]) == 13 and all(
        v[:2] == ["IDLE", "gpu:0"] for v in last["nodes"].values()
    )
    assert all(v["JobState"] == "COMPLETED" for v in last["jobs"].values())
    ordinary = demand["ordinary"]
    assert ordinary == ("v0003" if original else "v0006")
    during = snaps["during"]
    assert during["nodes"][ordinary][:2] == ["ALLOCATED", "gpu:8"]
    assert during["jobs"]["b"]["JobState"] == "RUNNING"
    assert during["jobs"]["risk"]["NodeList"] == (
        "v[0004-0005]" if original else "v[0003-0005]"
    )
    assert demand["first"] == ("QUEUED" if original else "OFFER")
    assert demand["grant"] == (None if original else receipt)
    job = first["jobs"]["risk"]["JobId"]
    stages = re.findall(
        rf"decision job={job} request={receipt['request']} status=(\w+) node=\w+ reason=\w+ elapsed_ms=(\d+)",
        log,
    )
    assert [k for k, _ in stages] == ["QUEUED", "OFFER", "DELIVERED", "NO_CAPACITY"]
    assert log.count("before=SUSPECT after=CHECKING") == 2
    for node in set((ordinary, receipt["new_host"])):
        states = re.findall(rf"state node={node} before=\w+ after=(\w+)", log)
        n = 2 if original else 1
        assert states.count("SUSPECT") == n and states.count("READY") == n + 1
        for i, s in enumerate(states):
            if s == "SUSPECT":
                assert states[i + 1 : i + 3] == ["CHECKING", "READY"]
    worker = rows(root / "b/worker.jsonl")
    assert worker[0]["job"] == during["jobs"]["b"]["JobId"]
    updates = [x for x in worker if x["event"] == "step"]
    assert [x["step"] for x in updates] == list(range(1, 27))
    assert worker[-1]["event"] == "done" and worker[-1]["steps"] == 26
    assert all(x["indices"] == list(range(6)) for x in updates)
    digest = [(x["gradient"], x["state"], x["losses"]) for x in updates]
    return (
        dict(
            host=ordinary,
            first=demand["first"],
            offered_ms=int(stages[1][1]),
            delivered_ms=int(stages[2][1]),
            rechecked=2,
            steps=len(updates),
            samples=6 * len(updates),
            idle_nodes=len(last["nodes"]),
        ),
        digest,
    )


def combined(run):
    root = run / "result/overlap"
    events = rows(root / "events.jsonl")
    desk = json.loads((root / "station/desk.json").read_text())
    site = (root / "site.log").read_text().splitlines()
    assert len(desk["cases"]) == len(desk["deliveries"]) == 4
    assert sum("SOP_SITE IMPACT " in x for x in site) == 4
    communications = {}
    for e in events:
        if e["event"] != "communication":
            continue
        actions = e["receipt"]
        assert (
            actions["restored"]
            and actions["duplicate_refusals"] == 4
            and actions["missing_receipts_held"] == 2
        )
        assert len(set(actions["grants"])) == len(actions["impacts"]) == 2
        for i, (request, impact) in enumerate(
            zip(actions["grants"], actions["impacts"])
        ):
            op = request[:16]
            job = e["job"]
            scope = f"{job}/{impact['attempt']}"
            assert desk["terminal"][scope]["proof"]["JobState"] == "COMPLETED"
            entry = desk["cases"][f"{scope}/0/IMPACT/{op}"]
            assert entry["job"] == job and entry["id"] == impact["operation"] == op
            assert entry["revision"] == i + 1 and entry["result"] == "resumed"
            assert (entry["basis"], entry["common"]) == [(41, 42), (44, 45)][i]
            assert entry["performance"] == "pending"
            assert (
                sum(
                    f"IMPACT job={job} " in line and f"/{op}/reroute/resumed/" in line
                    for line in site
                )
                == 1
            )
        communications[e["mode"]] = dict(
            operations=[x[:16] for x in actions["grants"]], resumed=[42, 45]
        )
    assert set(communications) == {"flight", "boundary"}
    inbox = root / "station/inbox/user"
    expected = []
    for key, notice in desk["deliveries"].items():
        assert notice["channel"] == "user"
        assert notice["route"] == ("slurm" if notice["native_rc"] == 0 else "inbox")
        if notice["route"] == "inbox":
            path = (
                inbox
                / notice["job"]
                / (hashlib.sha256(key.encode()).hexdigest() + ".json")
            )
            assert json.loads(path.read_text()) == dict(notice, route="pending")
            expected.append(path)
    assert sorted(expected) == sorted(inbox.glob("*/*.json"))
    quotes = {e["name"]: e["stats"] for e in events if e["event"] == "quotes"}
    assert {
        k: (v["before"], v["after"], len(v["skipped"])) for k, v in quotes.items()
    } == {"late1": (14, 0, 14), "history2": (72, 29, 43)}
    assert quotes["history2"]["skipped"][0] == 873
    log = (root / "controller.log").read_text()
    assert log.count("SOP_ASYNC quote job=") == 29
    return dict(
        communication=communications,
        notifications=len(desk["deliveries"]),
        fallback_inbox=len(expected),
        quote_count=29,
        skipped=57,
    )


def audit(before, after, run):
    b, bw = resource(before, True)
    a, aw = resource(after)
    c, cw = resource(run)
    assert bw == aw == cw
    return dict(before=b, after=a, combined=c, matched_steps=len(cw), **combined(run))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("before", "after", "run"):
        cli.add_argument(arg, type=Path)
    print(json.dumps(audit(**vars(cli.parse_args())), indent=2))
