"""Inject just a virtual NIC observation. Job and Slurm keep their real policies."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from threading import Barrier
import time
import json


def instrument(planner, port, order, emit):
    native_move, readback = port.move, port.readback
    sent = False

    def report():
        since = time.monotonic_ns()
        src = planner.view.instances[1]["host"]
        now = time.time_ns()
        proc = planner.view.instances[1]
        raw = dict(
            job=planner.inbox.job,
            **planner.inbox.binding,
            event="port_error",
            rank=1,
            peer=0,
            id=81,
            instance=proc["instance"],
            pid=proc["pid"],
            nic="sim_rdma0",
            port=1,
            qp=0,
            code=10,
            vendor_err=0,
            observed_ns=now,
        )
        # Use the live process identity and normal raw driver event reader.
        # Only the timing of a virtual sensor input is controlled here.
        with (planner.root / "rdma-1.jsonl").open("x") as stream:
            print(json.dumps(raw), file=stream)
            print(json.dumps(raw), file=stream)
        planner.inbox._node_evidence()
        updates = planner.inbox.take_anomalies()
        (event,) = [item for item in updates if item.symptom == "port_error"]
        planner.review_devices(updates)
        review = planner.reviews[src]
        assert review["status"] == "CHECKING", review
        emit(
            planner.root / "referral.json",
            dict(
                event=asdict(event), review=review, start=since, end=time.monotonic_ns()
            ),
        )

    def move(*args):
        nonlocal sent
        if sent:
            return native_move(*args)
        sent = True

        def submit():
            since = time.monotonic_ns()
            native_move(*args)
            emit(
                planner.root / "submitted.json",
                dict(start=since, end=time.monotonic_ns(), request=args[0].request_id),
            )

        if order == "parallel":
            gate = Barrier(2, timeout=4)
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(lambda: (gate.wait(), report()))
                gate.wait()
                submit()
                future.result()
        else:
            if order == "before":
                report()
            submit()
            if order == "queued":
                report()

    def receive():
        receipt = readback()
        if order == "delivered" and receipt and receipt["status"] == "DELIVERED":
            report()
        return receipt

    port.move, port.readback = move, receive
