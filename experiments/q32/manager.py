"""CM process for A. C runs the shared Q3.1 CM process."""

import json
import time
from cm_live import (
    root,
    expand,
    DistributedJobManager,
    bind_manager,
    TCPHealth,
    Event,
    EventType,
    JobCommand,
    atomic_json as emit,
)
from adapters.sharing import Sharing
from adapters.metastack.shared import Shared
from pair import get, spawn, wait, joined, launch_new


def main():
    expand.isolate()
    init = get(root / "allocation.json")
    m = DistributedJobManager(
        dict(
            job_name="train-" + root.name,
            job_id=init["job"],
            hostfile=str(root / "hosts"),
            cluster_schedule="SLURM",
        ),
        str(root),
    )
    channel = Shared(m.slurm_mgr, init["hosts"], init["attempt"], 0)
    bind_manager(m, init)
    session = Sharing(
        m.ctx.sop_planner,
        channel,
        init["job"],
        budget_ms=60000,
        profile=init["profile"],
    )
    drive_pair(m, init, session)


def drive_pair(m, init, session):
    m.log_monitor.train_samples = init["updates"] * 6
    p = m.ctx.sop_planner
    obs = m.ctx.sop_inbox._transport_health = TCPHealth()
    procs = spawn(root)

    def restart(activation):
        checkpoint = activation["checkpoint"]
        saved = obs.updates[0][checkpoint]["state"]
        if not saved or saved != obs.updates[1][checkpoint]["state"]:
            raise ValueError("inconsistent checkpoint state")
        emit(root / "retire.json", activation)
        old = joined(root, procs)
        if any(
            row.get("retired_by") != activation["request"] or row["pid"] != proc.pid
            for row, proc in zip(old, procs, strict=True)
        ):
            raise ValueError("retirement not confirmed by the original workers")
        if old[0]["step"] < activation["checkpoint"]:
            raise ValueError("future checkpoint")
        session.record("retired", last=old)
        session.port.reconcile(session.move, session.grant["allocation"])
        if not (root / "checkpoints" / f"iter_{checkpoint:07d}" / "model.pt").is_file():
            raise ValueError("checkpoint disappeared during retirement")
        procs[:] = launch_new(root, activation, init["updates"])
        proofs = wait(root / "next", procs, "proof")
        for rank, (proof, proc) in enumerate(zip(proofs, procs)):
            with (root / "next" / f"worker-{rank}.jsonl").open() as stream:
                loaded = json.loads(stream.readline())
            if (
                loaded["event"] != "restored"
                or loaded["rank"] != rank
                or loaded["worker_pid"] != proc.pid
                or proof["pid"] != proc.pid
                or loaded["host"] != activation["hosts"][rank]
                or loaded["step"] != checkpoint
                or loaded["state"] != saved
            ):
                raise ValueError("unverified checkpoint load")
        return proofs

    try:
        session.enable_execution(restart=restart)
        saved = 0
        emit(root / "manager.json", dict(job=init["job"]))
        end = time.monotonic() + 140
        while time.monotonic() < end:
            if (root / "saved.json").exists():
                step = get(root / "saved.json")
                if saved < step <= (p.updated or 0):
                    saved = step
                    m.event_bus.publish(
                        Event(
                            EventType.LOG_MONITOR,
                            dict(
                                p.inbox.binding,
                                type="checkpoint_saved",
                                iteration=saved,
                                path=str(root / "checkpoints"),
                            ),
                        )
                    )
            # A DP pair alone does not identify an endpoint. Require process-bound local evidence.
            local = [
                r
                for r, x in obs.switch.items()
                if x.get("local_shutdown")
                and p.view.instances.get(r, {}).get("pid") == x["worker_pid"]
            ]
            if len(local) == 1:
                session.profile["bottleneck_host"] = p.view.instances[local[0]]["host"]
            cmd = m._next_command()
            if cmd not in (JobCommand.NONE, JobCommand.PUBLISH_PLAN):
                raise RuntimeError(str(cmd))
            m._execute(cmd)
            if session.hold:
                raise RuntimeError(session.hold)
            if session.proof:
                m.ctx.node_pool_proxy.reconcile(session.proof["hosts"])
                last = joined(root / "next", procs)
                session.record("complete", epoch=1, step=last[0]["step"])
                return
            if p.updated == init["updates"]:
                session.cancel("finished")
                joined(root, procs)
                session.record("complete", epoch=0, step=p.updated)
                return
            if any(proc.poll() not in (0, None) for proc in procs):
                raise RuntimeError("training process failed")
        raise TimeoutError("CM did not finish")
    finally:
        session.close()
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(5)


if __name__ == "__main__":
    main()
