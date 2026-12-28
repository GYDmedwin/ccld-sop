"""Replay byte boundaries recorded at the Job inbox. No device or site calls."""

from dataclasses import asdict
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tools.replay_cm import Site, create_inbox, lines, manager, read, tick
from cluster_manager.runtime.sop_cli import read_training
from adapters.hardware import HostProbe, pci_address


def gpu_fixture(root, device):
    """Use the real GPU counter parser and PCI resolution on a temporary sysfs."""
    assert pci_address(device) == device and device
    hw = root / "devices" / device
    counter = hw / "ras/umc_err_count"
    counter.parent.mkdir(parents=True)
    card = root / "class/drm/card0"
    card.mkdir(parents=True)
    (card / "device").symlink_to(hw.resolve())
    counter.write_text("ue: 0\nce: 0\n")
    return counter


def append_inputs(source, root, offsets):
    for name, stop in offsets.items():
        if not re.fullmatch(
            r"train\.log|watch/watch\.jsonl|(?:steps|events|observations)/[0-9a-f]{32}\.jsonl",
            name,
        ):
            raise ValueError("unknown input stream")
        target = root / name
        target.parent.mkdir(exist_ok=True)
        start = target.stat().st_size if target.exists() else 0
        assert type(stop) is int and stop > start
        with (source / name).open("rb") as f:
            f.seek(start)
            block = f.read(stop - start)
        assert len(block) == stop - start and block.endswith(b"\n")
        with target.open("ab") as out:
            out.write(block)


def inputs(source, root, batches):
    """Release only the log prefixes and training markers visible at this batch."""
    files = {}
    for f in source.glob("worker-*.jsonl"):
        files[f.name] = iter(
            row for row in lines(f) if row["event"] in ("layout", "enter", "update")
        )
    heads = {name: next(rows, None) for name, rows in files.items()}
    for frame in batches:
        append_inputs(source, root, frame["offsets"])
        for name, rows in files.items():
            while heads[name] and heads[name]["ns"] <= frame["time_ns"]:
                with (root / name).open("a") as out:
                    print(json.dumps(heads[name]), file=out)
                heads[name] = next(rows, None)
        yield frame


def play(source, *, at=None, gpu=None):
    """Only the sensor reading differs across arms. The job never sees the trial name."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        meta = read(source / "manifest.json")
        create_inbox(root, meta, read(source / "domain.json"))
        starts = [lines(f)[0] for f in (source / "events").glob("*.jsonl")]
        (host,) = {r["host"] for r in starts}
        site = Site([host], [host])
        sysfs = root / "sys"
        if gpu:
            counter = gpu_fixture(sysfs, gpu)
        elif at is not None:
            counter = sysfs / "devices/system/edac/mc/mc0/ue_count"
            counter.parent.mkdir(parents=True)
            counter.write_text("0\n")
        batches = lines(source / "batches.jsonl")
        with patch("time.time_ns", return_value=batches[0]["time_ns"]) as clock:
            probe = HostProbe(sysfs)
            probe.host = host
            with patch("adapters.runtime.HostProbe", return_value=probe):
                job = manager(root, site)
            inbox = job.ctx.sop_inbox
            for i, frame in enumerate(inputs(source, root, batches)):
                clock.return_value = frame["time_ns"]
                if i == at:
                    counter.write_text("ue: 1\nce: 0\n" if gpu else "1\n")
                read_training(inbox, job.event_bus)
                plan, _ = tick(job)
                view = inbox.view.status()
                updates = job.ctx.sop_planner.runtime_updates
                yield dict(
                    assessment=view["assessment"],
                    common_update=view["step_evidence"]["common_update"],
                    decision=[plan["action"], plan["reason"]],
                    events=json.loads(json.dumps([asdict(e) for e in updates])),
                )
