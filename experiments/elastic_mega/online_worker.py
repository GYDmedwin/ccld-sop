"""Training-side checkpoint transport and measurement for the live return test."""

import io
import json
from pathlib import Path
import time

import torch
import torch.distributed as dist

from adapters.megatron_shards import export_parts


def broadcast_shard(step, members, device, group):
    """The retained DP replica has all original-TP files. Refill its peer over RCCL."""
    src = members[0]
    owner = dist.get_rank() == src
    path = Path("save") / f"iter_{step:07d}" / f"{src}.pt"
    data = path.read_bytes() if owner else b""
    n = torch.tensor([len(data)], device=device, dtype=torch.long)
    dist.broadcast(n, src=src, group=group)
    size = int(n.item())
    if size <= 0:
        raise ValueError("missing canonical shard")
    buf = (
        torch.frombuffer(bytearray(data), dtype=torch.uint8).to(device)
        if owner
        else torch.empty(size, dtype=torch.uint8, device=device)
    )
    dist.broadcast(buf, src=src, group=group)
    return torch.load(
        io.BytesIO(buf.cpu().numpy().tobytes()), map_location="cpu", weights_only=True
    )


class Progress:
    """One local inbox stream. No pricing, scheduler RPC or reply in the training loop."""

    def __init__(self, path, receipts, group, rank, world):
        self.path, self.receipts, self.group = path, receipts, group
        self.rank, self.world = rank, world
        self.offset = 0

    def update(self, step, duration, state, indices, dp_rank):
        hashes = None
        if state:
            folder = Path("save") / f"iter_{step:07d}"
            hashes = export_parts(state, indices, None if dp_rank else folder)
        with self.receipts.open() as stream:
            stream.seek(self.offset)
            row = json.loads(stream.readline())
            self.offset = stream.tell()
        assert row["iteration"] == step
        data = [None] * self.world if self.rank == 0 else None
        dist.gather_object((row, duration, hashes), data, dst=0, group=self.group)
        if data:
            with (self.path / "updates.jsonl").open("a") as stream:
                print(
                    json.dumps(
                        dict(step=step, mono=time.monotonic_ns(), members=data),
                        allow_nan=False,
                    ),
                    file=stream,
                )
        stop = torch.tensor([int(self.rank == 0 and (self.path / "retire").exists())])
        dist.broadcast(stop, src=0, group=self.group)
        return bool(stop.item())
