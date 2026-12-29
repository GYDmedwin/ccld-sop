"""A restartable decision process. Training is owned by the independent supervisor."""

import time
import json
import secrets
from dataclasses import asdict
from ccld_sop.capacity import Request
from ccld_sop.opportunity import Work
from contextlib import closing, ExitStack
from cm_live import (
    root,
    expand,
    DistributedJobManager,
    bind_manager,
    TCPHealth,
    atomic_json as emit,
    read,
)
from adapters.job_link import JobLink
from adapters.metastack.shared import Shared


def lose_delivery(session, req, source):
    # The controller completes the original RPC. Only the harness sees the reply.
    port = session.port

    def no_reply():
        grant = port.readback()
        assert grant["status"] == "DELIVERED"
        raise TimeoutError("dropped reply after committed merge")

    def offline(request):
        assert request == req
        raise TimeoutError("independent read unavailable")

    port.lookup_delivery = offline
    session.move, session.source = req, source
    session.receiving = session.queue.submit(no_reply)

    def failed():
        session.poll()
        return session.lost_reply is not None and session.lookup is None

    deadline = time.monotonic() + 8
    while not failed():
        if time.monotonic() > deadline:
            raise TimeoutError("failure did not reach Job")
        time.sleep(0.02)
    assert session.grant is None and not session.hold
    emit(
        session.planner.root / "before-use.json",
        dict(request=req.request_id, status="UNCONFIRMED"),
    )


def main():
    expand.isolate()
    init = read("allocation.json")
    job = init["job"]
    scope = (job, init["attempt"], init["epoch"])
    m = DistributedJobManager(
        dict(
            job_name="train-" + root.name,
            job_id=job,
            hostfile=str(root / "hosts"),
            cluster_schedule="SLURM",
        ),
        str(root),
    )
    bind_manager(m, init)
    p = m.ctx.sop_planner
    p.inbox._transport_health = TCPHealth()
    m.log_monitor.train_samples = init["updates"] * 6

    def lookup(j):
        state, hosts = expand.inspect(j)
        assert j == job and state["Restarts"] == "0" and state["JobState"] == "RUNNING"
        return scope, hosts

    late = init.get("lost_reply", False)
    with JobLink(p, job, lookup, interval=0.12) as link, closing(
        p.reports
    ), ExitStack() as sessions:
        port = Shared(m.slurm_mgr, init["hosts"], *scope[1:])
        while not (root / "finish").exists():
            m._execute(m._next_command())
            if link.active and not p.reports.port:
                if late and not link.accepted:
                    from adapters.sharing import Sharing

                    session = sessions.enter_context(
                        closing(Sharing(p, port, job, profile={}, budget_ms=30000))
                    )
                elif root.name == "holder":
                    from adapters.coordination import Coordination

                    sessions.enter_context(
                        closing(Coordination(p, port, job, budget_ms=30000))
                    )
                else:
                    p.reports.connect(port)
                emit(
                    root / "online.json",
                    dict(
                        boot=link.boot,
                        accepted=link.accepted,
                        common=p.view.steps.updated,
                        duties=getattr(link, "duties", {}),
                    ),
                )
            # Controlled demand, real allocation. Stop between delivery and
            # execution so a live grant and a training impact overlap.
            if (
                root.name == "a"
                and link.active
                and not link.accepted
                and (p.view.steps.updated or 0) >= 46
                and (root / "job-impact-sent.json").exists()
            ):
                i = p.view.steps.updated
                req = Request(
                    *scope, secrets.token_hex(8), i, 0, 1, tuple(init["hosts"])
                )
                source = init["hosts"][1]
                work = Work(i, 1100, 17, 129000, 236000, 83000)
                port.move(req, source, work, 30000)
                with (root / "capacity.jsonl").open("a") as stream:
                    print(
                        json.dumps(
                            dict(
                                event="move",
                                request=asdict(req),
                                source=source,
                                work=asdict(work),
                            )
                        ),
                        file=stream,
                    )
                deadline = time.monotonic() + 8
                while port.status(req) != "OFFER" and time.monotonic() < deadline:
                    time.sleep(0.04)
                if late:
                    lose_delivery(session, req, source)
                else:
                    grant = port.readback()
                    assert grant["status"] == "DELIVERED"
                    emit(root / "before-use.json", grant)
                time.sleep(10)
                raise RuntimeError("missed injection point")
            time.sleep(0.04)


if __name__ == "__main__":
    main()
