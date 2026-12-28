"""Single-thread CPU training proxy for the role experiment's admission window."""

import json
import os
from pathlib import Path
from statistics import median
import sys
import time

from kernel import Encoder, digest, torch, update


def write(path, **record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record) + "\n")
    tmp.replace(path)


def main(name):
    if name not in ("x", "y", "z"):
        raise ValueError(name)
    root = Path(os.environ["OUT"])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    encoder = Encoder(1)
    ids = list(range(6))

    def fresh():
        w = torch.nn.Parameter(torch.zeros(64))
        return w, torch.zeros_like(w)

    def train(w, momentum, step):
        encoder.run(w, step, ids, 1)
        update(w, momentum, w.grad)
        return digest(w, momentum)

    # Discard the warmup state before preparing the job.
    w, momentum = fresh()
    train(w, momentum, 1)
    times = []
    for step in range(2, 9):
        start = time.monotonic_ns()
        train(w, momentum, step)
        times.append((time.monotonic_ns() - start) // 1000)

    previous, saved_step = {"x": (10, 8), "y": (0, 0), "z": (1, 1)}[name]
    checkpoint = root / f"checkpoint-{name}.pt"
    expected = {}
    w, momentum = fresh()
    for step in range(1, previous + 1):
        state = train(w, momentum, step)
        if step == saved_step:
            tmp = checkpoint.with_suffix(".tmp")
            torch.save((w.detach(), momentum), tmp)
            tmp.replace(checkpoint)
        if step >= saved_step:
            expected[str(step)] = state
    del w, momentum
    write(
        root / f"ready-{name}.json",
        unit_us=int(median(times)),
        obs_us=times,
        previous=previous,
        expected=expected,
        pid=os.getpid(),
    )

    go = root / f"go-{name}.json"
    deadline = time.monotonic() + 100
    while not go.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(go)
        time.sleep(0.002)
    request = json.loads(go.read_text())
    host, end = request["host"], request["end_ns"]
    start = time.monotonic_ns()
    first = last = final = None
    updates = 0
    replayed = {}
    if host is not None and start < end:
        if saved_step:
            saved, momentum = torch.load(
                checkpoint, map_location="cpu", weights_only=True
            )
            w = torch.nn.Parameter(saved)
            replayed[str(saved_step)] = digest(w, momentum)
            for step in range(saved_step + 1, previous + 1):
                replayed[str(step)] = train(w, momentum, step)
            if replayed != expected:
                raise RuntimeError("restored weights or replayed updates diverged")
        else:
            w, momentum = fresh()
        while time.monotonic_ns() < end:
            state = train(w, momentum, previous + updates + 1)
            completed = time.monotonic_ns()
            if completed > end:
                break
            updates += 1
            first = first or completed
            last = completed
            final = state
    write(
        root / f"done-{name}.json",
        host=host,
        start_ns=start,
        end_ns=end,
        first_ns=first,
        last_ns=last,
        updates=updates,
        samples=updates * len(ids),
        previous=previous,
        replayed=replayed,
        state=final,
    )


if __name__ == "__main__":
    main(sys.argv[1])
