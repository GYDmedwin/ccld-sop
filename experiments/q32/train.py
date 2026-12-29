"""A uses Q3.1's TCP gradient exchange with the same six samples as B and C."""

import hashlib
import time
import json
from transport import (
    root,
    rank,
    init,
    pid,
    meta,
    wait,
    link,
    step,
    receive,
    log,
    clock,
    atomic_json,
    report_step,
    torch,
    socket,
)
from kernel import Encoder, digest, update
from pair import retirement

epoch = init["epoch"]
host = init["hosts"][rank]
with (root / f"events/{rank}.jsonl").open("x") as stream:
    print(
        json.dumps(
            dict(
                meta,
                kind="process_start",
                pid=pid,
                host=host,
                device="0",
                observed_mono_ns=clock(),
            )
        ),
        file=stream,
    )
paths = link()
encoder = Encoder(1)
w = torch.nn.Parameter(torch.zeros(64))
moment = torch.zeros_like(w)
start = init.get("checkpoint", 0)
if epoch:
    src = root.parent / "checkpoints" / f"iter_{start:07d}" / "model.pt"
    data = torch.load(src, map_location="cpu", weights_only=True)
    assert data["step"] == start and data["attempt"] == init["attempt"]
    with torch.no_grad():
        w.copy_(data["w"])
        moment.copy_(data["moment"])
    log(
        "worker",
        "restored",
        mono=clock(),
        step=start,
        state=digest(w, moment),
        host=host,
    )
log(
    "worker",
    "layout",
    mono=clock(),
    seq=1,
    buckets=[64],
    groups={"dp": [0, 1]},
    host=host,
)
atomic_json(root / f"ready-{rank}.json", pid)
wait(root / "window.json")
lane = 0
retired_by = None
indices = list(range(rank, 6, 2))
for i in range(start + 1, init["updates"] + 1):
    begin = clock()
    losses = encoder.run(w, i, indices, 1)
    issued = clock()
    if i == 41 and not epoch and (init["delay_ms"] or init.get("reroute")):
        if rank == 1:
            paths[0].shutdown(socket.SHUT_WR)
            assert receive(paths[1], 1) == b"R"
        else:
            try:
                receive(paths[0], 1)
            except EOFError:
                paths[1].sendall(b"R")
            else:
                raise RuntimeError("primary still active")
        lane = 1
    if lane and init["delay_ms"]:
        time.sleep(init["delay_ms"] / 1000)
    total = step(paths[lane], i, w.grad)
    end = clock()
    if i == 41 and lane:
        log(
            "transport",
            "reconnected" if rank else "peer_eof",
            seq=i,
            mono=end,
            peer=1 - rank,
            lane=lane,
            local_shutdown=bool(rank),
            digest=digest(total),
        )
    log(
        "collective",
        "sum",
        start=issued,
        ms=(end - issued) / 1e6,
        count=64,
        comm="tcp",
        seq=i,
        local_rank=rank,
        lane=lane,
    )
    update(w, moment, total)
    state = digest(w, moment)
    log(
        "worker",
        "update",
        begin=begin,
        mono=clock(),
        step=i,
        samples=i * 6,
        indices=indices,
        losses=losses,
        gradient=digest(total),
        state=state,
    )
    if rank == 0 and not epoch and i % 8 == 0:
        directory = root / "checkpoints" / f"iter_{i:07d}"
        directory.mkdir(parents=True)
        torch.save(
            dict(w=w.detach(), moment=moment, step=i, attempt=init["attempt"]),
            directory / "model.pt",
        )
        atomic_json(root / "saved.json", i)
    report_step(i, False, 6 * i)
    if epoch and i == start + 1:
        atomic_json(
            root / f"proof-{rank}.json",
            dict(
                job=init["job"],
                attempt=init["attempt"],
                request=init["request"],
                epoch=epoch,
                rank=rank,
                pid=pid,
                host=host,
                step=i,
                mono=clock(),
                state=state,
                gradient=digest(total),
            ),
        )
    # Both ranks leave the old generation on exactly the same boundary.
    if rank == 0:
        retired_by = retirement(root / "retire.json", init, i)
        paths[lane].sendall(b"X" + retired_by.encode() if retired_by else b".")
    elif receive(paths[lane], 1) == b"X":
        retired_by = receive(paths[lane], 16).decode()
        if retired_by != retirement(root / "retire.json", init, i):
            raise ValueError("retirement command changed between peers")
    if retired_by:
        break
    # Optional fault-injection barrier in the private CPU lab. The supervisor
    # can now interrupt either worker at a reproducible, completed update.
    if i == init.get("pause_after"):
        atomic_json(root / f"paused-{rank}.json", i)
        wait(root / "resume.json")
for conn in paths:
    conn.close()
atomic_json(
    root / f"done-{rank}.json",
    dict(step=i, mono=clock(), state=state, pid=pid, retired_by=retired_by),
)
