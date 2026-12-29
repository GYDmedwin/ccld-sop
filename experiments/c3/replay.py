"""Replay accepted J3 fixture messages. No contact with a scheduler or user."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from experiments.c1.verify import read, rows
from tools import replay_cm  # load the pinned local training adapter
from adapters.metastack.incidents import IncidentDesk


def decision(path):
    report = read(path / "verification.json")
    with TemporaryDirectory() as tmp:
        desk = IncidentDesk(tmp)
        count = 0
        events = path / "site.jsonl"
        if not events.is_file():
            assert (
                report["case"] in ("clean", "inquiry") and report["notifications"] == 0
            )
        for e in rows(events) if events.is_file() else ():
            if e["rc"]:
                continue
            command = e["command"]
            if command.startswith("SOP3:HELP:"):
                desk.consume(f"SOP_SITE HELP job=1 record={command}")
            if command.startswith("SOP3:IMPACT:"):
                notify = int(e["notifications"] > count)
                desk.consume(
                    f"SOP_SITE IMPACT job=1 notify={notify} rc=0 record={command}"
                )
            count = e["notifications"]
            parts = e["mailbox"].split(":")
            if parts[0] in ("VERIFIED", "DELIVERED", "NO_CAPACITY"):
                # These J3 cases add one node after an exit, without a departing source.
                status, req, node = parts
                desk.consume(
                    f"SOP_SITE RESOURCE job=1 request={req} status={status} target={node} source=- ticket=-"
                )
            desk.deliver(lambda *_: "inbox")
        notices = list(desk.deliveries.values())
        return dict(
            user=[n["kind"] for n in notices if n["channel"] == "user"],
            operator=[n["kind"] for n in notices if n["channel"] == "operator"],
            pending=[k for k, v in desk.status("1")["pending"].items() if v],
            final=report["final"],
            help_step=(report["assistance"] or {}).get("common"),
            first=(report["resumption"] or {}).get("step"),
        )


def verify(root, retest=None):
    blocked = ("unusable", "exhausted", "expired")
    result = {
        case: decision(retest if retest and case == "ack_missing" else root / case)
        for case in ("clean", "inquiry", *blocked, "ack_lost", "ack_missing")
    }
    for name in blocked:
        r = result[name]
        assert r["user"] == ["blocked"] and r["operator"] == ["review"]
        assert r["final"] is None and sorted(r["pending"]) == ["help", "training"]
    for name in ("clean", "inquiry"):
        assert not result[name]["user"] and not result[name]["operator"]
    for name in ("ack_missing", "ack_lost"):
        r = result[name]
        assert r["final"] == 160 and r["user"] == ["impact"]
    assert not result["ack_lost"]["pending"] and not result["ack_lost"]["operator"]
    missing = result["ack_missing"]
    assert missing["operator"] == ["review"] and sorted(missing["pending"]) == [
        "help",
        "transfer",
    ]
    assert missing["help_step"] == missing["first"] == 25
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--retest", type=Path, help="isolated rerun of ack_missing, if separate"
    )
    args = parser.parse_args()
    print(json.dumps(verify(args.root, args.retest), indent=2))
