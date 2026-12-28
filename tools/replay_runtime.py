"""Read only archived runtime inputs. No planner, site, network or fault injector."""

from dataclasses import asdict
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.replay_cm import OUTPUT, lines, read, restore_inputs
from cluster_manager.runtime.sop_cli import EventBus, read_training
from adapters.runtime import RuntimeInbox
from experiments.one_side.boundary import BoundaryHealth


def replay(source):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        restore_inputs(source, root)
        for pattern in ("rdma-*.jsonl", "hardware/*.jsonl", "observations/*.jsonl"):
            for path in source.glob(pattern):
                dest = root / path.relative_to(source)
                dest.parent.mkdir(exist_ok=True)
                shutil.copyfile(path, dest)
        transport = (source / "transport-0.jsonl").exists()
        for pat, events in (
            ("worker-*.jsonl", {"layout", "enter", "update"}),
            ("collective-*.jsonl", None),
            (
                "transport-*.jsonl",
                {
                    "primary_rts",
                    "both_rts",
                    "progress",
                    "boundary_switch",
                    "rx_cq_error",
                    "replay",
                    "failed",
                    "acked",
                    "delivered",
                    "close",
                },
            ),
        ):
            for path in source.glob(pat):
                with (root / path.name).open("w") as f:
                    for row in lines(path):
                        if events is None or row.get("event") in events:
                            print(json.dumps(row), file=f)
        if (source / "train.log").exists():
            with (root / "train.log").open("w") as f:
                for line in (source / "train.log").read_text().splitlines():
                    if "iteration " in line and "consumed samples:" in line:
                        print(line, file=f)
        inbox = RuntimeInbox(root, read(root / "manifest.json")["job"], local_hardware=False)
        if transport:
            inbox._transport_health = BoundaryHealth()
        bus = EventBus()
        events = []
        while True:
            offsets = inbox.offsets.copy()
            inbox.next_poll = 0
            read_training(inbox, bus)
            inbox.poll(bus)
            while (event := bus.get_event_nowait()) is not None:
                inbox.receive(event)
            if transport:
                inbox.poll_transport()
            events.extend(inbox.take_anomalies())
            if offsets == inbox.offsets:
                break
        return events


def sources():
    for d in sorted((OUTPUT / "CCLD-Megatron/evidence").glob("c[12]/result/*")):
        if (d / "manifest.json").exists():
            yield d
    yield OUTPUT / "CCLD-Q1/evidence/result/interrupted"
    yield OUTPUT / "CCLD-StreamHybrid/runs/confirm/result/node-0/auto1"


def summarize(events):
    current = {e.event_id: e for e in events}
    observations = {(e.symptom, e.domain, e.step, e.common_update) for e in current.values()}
    return sorted(observations, key=repr)


if __name__ == "__main__":
    if sys.argv[1:]:
        for event in replay(Path(sys.argv[1])):
            print(json.dumps(asdict(event)))
    else:
        for source in sources():
            print(source.name, summarize(replay(source)))
