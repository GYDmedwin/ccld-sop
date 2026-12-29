"""Expose supported Megatron layouts to the job's existing elastic selector.

The dense, non-interleaved backend keeps pipeline stages fixed. Rank order is
tp-pp-dp. A smaller TP group owns several contiguous old tensor partitions.
"""

from hashlib import sha256
import json
from statistics import median

from ccld_sop.elastic import Partition, Snapshot


def digest(value):
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def groups(tp, pp, dp):
    layers = (("TP", tp, 1), ("PP", pp, tp), ("DP", dp, tp * pp))
    return tuple(
        (axis, tuple(r + i * stride for i in range(size)))
        for axis, size, stride in layers
        for r in range(tp * pp * dp)
        if (r // stride) % size == 0
    )


def pieces(old_tp, tp, pp, rank):
    """Return the source indices within one complete DP replica."""
    if old_tp % tp:
        raise ValueError("non-integral tensor merge")
    width = old_tp // tp
    start = (rank % (tp * pp)) * width
    return range(start, start + width)


def catalogue(binding, rows, inventory, *, step, end, batch, tp, pp):
    """One balanced placement per supported shape on these two authorized hosts.

    inventory is read again before and after retiring the previous group.
    A candidate is never allowed to use a slot that was not in the old job.
    """
    world = len(rows)
    if not world or world % (tp * pp):
        raise ValueError("incomplete source world")
    copies = world // (tp * pp)
    hosts = tuple(dict.fromkeys(x["host"] for x in rows))
    original = [(x["host"], str(x["device"])) for x in rows]
    if (
        len(hosts) != 2
        or len(set(original)) != world
        or set(original) != set(inventory)
    ):
        raise ValueError("incomplete device inventory")
    shards = []
    for rank, row in enumerate(rows):
        save = row["saved"]
        if (
            row["rank"] != rank
            or row["attempt"] != binding["attempt"]
            or row["epoch"] != binding["epoch"]
            or save["step"] != step
            or save["cursor"] != step * batch
            or save["tp"] != tp
            or save["pp"] != pp
            or save["dp"] != copies
            or save["index"] != rank % (tp * pp)
            or not save["digest"]
        ):
            raise ValueError("inconsistent source shard")
        if rank < tp * pp:
            shards.append(save["digest"])
        elif shards[rank % (tp * pp)] != save["digest"]:
            raise ValueError("disagreeing DP copies")
    checkpoint = digest([binding, step, batch, tp, pp, shards])
    usable = {
        h: [slot for slot in original if slot[0] == h and inventory[slot] > 0]
        for h in hosts
    }
    # Estimates from the interrupted run. They rank local layouts only.
    peak = max(x["peak"] for x in rows)
    train_s = median(x["train_s"] for x in rows)
    load_s = max(x["saved"]["write_s"] for x in rows)
    profiles = []
    for target_tp in range(tp, 0, -1):
        if tp % target_tp:
            continue
        factor = tp // target_tp
        for dp in range(1, world // (target_tp * pp) + 1):
            n = dp * target_tp * pp
            if batch % dp or n % len(hosts):
                continue
            slots = tuple(s for h in hosts for s in usable[h][: n // len(hosts)])
            if len(slots) != n:
                continue
            proofs = tuple(
                digest([shards[i] for i in pieces(tp, target_tp, pp, rank)])
                for rank in range(n)
            )
            profiles.append(
                Partition(
                    f"dp{dp}-tp{target_tp}-pp{pp}",
                    slots,
                    groups(target_tp, pp, dp),
                    (peak * factor,) * n,
                    load_s * factor,
                    train_s * world / n,
                    proofs,
                )
            )
    return Snapshot(
        **binding,
        step=step,
        checkpoint_id=checkpoint,
        consumed_samples=step * batch,
        global_batch=batch,
        goal_step=end,
        usable_bytes=inventory,
        profiles=tuple(profiles),
    )


def original_index(proofs, tp, pp, reduced_tp, dp):
    """All current ranks must agree on every canonical shard before promotion."""
    n = reduced_tp * pp
    if not n or not dp or len(proofs) != n * dp:
        raise ValueError("missing writers")
    index = [None] * (tp * pp)
    for rank, values in enumerate(proofs):
        ids = pieces(tp, reduced_tp, pp, rank)
        if len(values) != len(ids):
            raise ValueError("incomplete export")
        for i, item in zip(ids, values):
            if not item or (rank >= n and index[i] != item):
                raise ValueError("disagreeing checkpoint replicas")
            index[i] = item
    if not all(index):
        raise ValueError("incomplete checkpoint")
    return index
