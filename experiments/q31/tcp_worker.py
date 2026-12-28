"""Two CPU PyTorch ranks. Loss of a private TCP stream at an update boundary."""

import hashlib, json, os, socket, struct, sys, time
from pathlib import Path

import torch
from cluster_manager.runtime.sop import atomic_json
from cluster_manager.runtime.step_receipt import report_step

root = Path(os.environ["DEST"])
rank = int(sys.argv[1])
init = json.loads((root / "allocation.json").read_text())
meta = dict(
    job=init["job"],
    attempt=init["attempt"],
    epoch=0,
    rank=rank,
    instance=f'{init["attempt"]}-{rank}'
    + (f'-e{init["epoch"]}' if init.get("epoch") else ""),
)
pid = os.getpid()
os.environ["CCLD_SOP_RECEIPT"] = json.dumps(
    dict(meta, path=str(root / "steps" / (meta["instance"] + ".jsonl")))
)
clock = time.monotonic_ns


def log(kind, event, **fields):
    with (root / f"{kind}-{rank}.jsonl").open("a") as stream:
        print(
            json.dumps(dict(event=event, rank=rank, worker_pid=pid, **fields)),
            file=stream,
        )


def wait(path):
    end = time.monotonic() + 60
    while not path.exists():
        if time.monotonic() > end:
            raise TimeoutError(str(path))
        time.sleep(0.01)
    return json.loads(path.read_text())


def link():
    if rank == 0:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            listener.settimeout(24)
            atomic_json(root / "port.json", listener.getsockname()[1])
            paths = [listener.accept()[0] for _ in range(2)]
    else:
        paths = [
            socket.create_connection(
                ("127.0.0.1", wait(root / "port.json")), timeout=24
            )
            for _ in range(2)
        ]
    for sock in paths:
        sock.settimeout(12)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return paths


def receive(sock, n):
    data = bytearray()
    while len(data) < n:
        part = sock.recv(n - len(data))
        if not part:
            if data:
                raise RuntimeError("ambiguous partial transfer")
            raise EOFError
        data.extend(part)
    return data


def step(sock, i, grad):
    header = struct.pack("!I", i)
    if rank:
        sock.sendall(header + grad.numpy().tobytes())
        reply = receive(sock, 260)
        assert reply[:4] == header
        total = torch.frombuffer(reply, dtype=torch.float32, offset=4)
        sock.sendall(header)
    else:
        received = receive(sock, 260)
        assert received[:4] == header
        total = grad + torch.frombuffer(received, dtype=torch.float32, offset=4)
        sock.sendall(header + total.numpy().tobytes())
        assert receive(sock, 4) == header
    return total


with (root / f"events/{rank}.jsonl").open("x") as stream:
    print(
        json.dumps(
            dict(
                meta,
                kind="process_start",
                pid=pid,
                host=init["hosts"][rank],
                observed_mono_ns=clock(),
            )
        ),
        file=stream,
    )
paths = link()
w = torch.nn.Parameter(torch.zeros(64))
x = torch.arange(64, dtype=torch.float32) / 64
log("worker", "layout", mono=clock(), seq=1, buckets=[64], groups={"dp": [0, 1]})
atomic_json(root / f"ready-{rank}.json", pid)
wait(root / "window.json")
lane = 0
for i in range(1, init["updates"] + 1):
    begin = clock()
    time.sleep(0.015)
    loss = ((w - x * (rank + 1) - (i % 7) / 100) ** 2).sum()
    loss.backward()
    start = clock()
    if i == 41 and rank == 1:
        paths[0].shutdown(socket.SHUT_WR)
        # The peer must independently observe EOF before enabling standby.
        assert receive(paths[1], 1) == b"R"
        lane = 1
    if i == 41 and rank == 0:
        try:
            receive(paths[0], 1)
        except EOFError:
            paths[1].sendall(b"R")
            lane = 1
        else:
            raise RuntimeError("primary still available")
    if lane:
        time.sleep(0.044)  # Controlled slow backup path.
    total = step(paths[lane], i, w.grad)
    end = clock()
    if i == 41:
        log(
            "transport",
            "reconnected" if rank else "peer_eof",
            seq=i,
            mono=end,
            peer=1 - rank,
            lane=lane,
            digest=hashlib.sha256(total.numpy().tobytes()).hexdigest(),
        )
    log(
        "collective",
        "sum",
        start=start,
        ms=(end - start) / 1e6,
        count=64,
        comm="tcp",
        seq=i,
        local_rank=rank,
        lane=lane,
    )
    with torch.no_grad():
        w.sub_(total * 0.01)
        w.grad = None
    log(
        "worker",
        "update",
        begin=begin,
        mono=clock(),
        step=i,
        samples=i * 2,
        loss=loss.item(),
        digest=hashlib.sha256(w.detach().numpy().tobytes()).hexdigest(),
    )
    if i == 64 and rank == 0:
        directory = root / "checkpoints" / f"iter_{i:07d}"
        directory.mkdir(parents=True)
        torch.save(dict(w=w.detach(), iteration=i), directory / "model.pt")
        atomic_json(root / "saved.json", i)
    report_step(i, False, i * 2)
for sock in paths:
    sock.close()
atomic_json(root / f"done-{rank}.json", i)
