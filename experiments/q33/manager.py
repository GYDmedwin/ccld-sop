"""Run the registered Cluster Manager on the existing virtual job."""

import json, time
from cm_live import (
    root,
    read,
    expand,
    Inventory,
    bind_manager,
    bind_dp,
    DistributedJobManager,
    atomic_json,
    drive,
    deadline,
)
from adapters.metastack.standby import Standby
from adapters.standby import Owner, StandbyCoordination


def record(event, **kw):
    with (root / "standby.jsonl").open("a") as out:
        print(json.dumps(dict(event=event, mono=time.monotonic_ns(), **kw)), file=out)


def main():
    expand.isolate()
    init = read("allocation.json")
    m = DistributedJobManager(
        dict(
            job_name="train-" + root.name,
            job_id=init["job"],
            hostfile=str(root / "hosts"),
            cluster_schedule="SLURM",
        ),
        str(root),
    )
    ok, owned = m.slurm_mgr.get_job_nodes(verbose=False)
    assert ok
    port = Standby(m.slurm_mgr, owned, init["attempt"], 0)
    pool = Inventory(m.slurm_mgr, init["hosts"])
    owner = b = None
    if init.get("engine") != "tcp":
        atomic_json(root / "manager.json", dict(job=init["job"]))
        owner = Owner(port, pool, read("startup.json"), init["lendable"], record)
        atomic_json(root / "registered.json", owner.info)

        # The agent publishes a consistent survivor binding on interruption.
        def interrupted():
            return (root / "state.json").exists() or (root / "armed").exists()

        while not interrupted():
            if time.monotonic() > deadline:
                raise TimeoutError("binding")
            owner.poll(interrupted)
            time.sleep(0.075)
        b = bind_dp(init)
    bind_manager(m, init, pool)
    p = m.ctx.sop_planner
    session = StandbyCoordination(
        p,
        owner,
        port=port,
        profile=init.get("profile"),
        budget_ms=init.get("budget_ms", 30000),
    )
    if b is None:
        from pair_driver import drive_pair

        return drive_pair(m, init, session)
    drive(m, init, session, b)


if __name__ == "__main__":
    main()
