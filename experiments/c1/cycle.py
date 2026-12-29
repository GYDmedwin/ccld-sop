"""Keep the native job, manager and live workers across a second incident."""

import cm_live
from adapters.metastack.shared import Shared
from adapters.sharing import Sharing
from cm_live import Event, EventType, atomic_json as emit, bind_manager
from pair import get


def drive(manager, folder, init, run):
    procs = None
    try:
        while True:
            cm_live.root = folder
            bind_manager(manager, init)
            planner = manager.ctx.sop_planner
            port = Shared(manager.slurm_mgr, init["hosts"], init["attempt"], init["epoch"])
            session = Sharing(
                planner, port, init["job"], budget_ms=60000,
                profile=dict(init["profile"]), dual=True,
            )
            if procs:
                # The previous executor verified both actual loads and first
                # updates. Do not reuse an old transport observer or offer.
                manager.event_bus.publish(Event(EventType.LOG_MONITOR, dict(
                    planner.inbox.binding, type="checkpoint_loaded",
                    iteration=init["checkpoint"], path=str(folder / "checkpoints"),
                )))
                from incident import instrument
                instrument(planner, port, "before", emit)
            live = run(manager, init, session, folder, procs)
            if live is None:
                return
            procs = live
            folder = folder / "next"
            previous = init
            init = get(folder / "allocation.json")
            assert init["attempt"] == previous["attempt"]
            assert init["job"] == previous["job"] and init["epoch"] == previous["epoch"] + 1
            assert init["request"] == session.move.request_id
            assert init["hosts"][1] == session.grant["new_host"]
            emit(folder / "domain.json", get(folder.parent / "domain.json"))
            emit(folder / "manifest.json", dict(
                job=init["job"], attempt=init["attempt"], epoch=init["epoch"],
                resume_step=init["checkpoint"], step_receipts=True,
                checkpoint=str(folder / "checkpoints"),
            ))
    finally:
        for child in procs or ():
            if child.poll() is None:
                child.terminate()
                child.wait(5)
