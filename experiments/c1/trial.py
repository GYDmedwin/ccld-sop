"""Four independent managers. The driver supplies only faults and site checks."""

from pathlib import Path
import secrets
import time

from base_work import (
    alert, cfg, children, e, emit, inject, inv, jobs, read, stamp, start, until,
)


def launch(key, hosts, profile=None, faults=0):
    folder = Path.cwd() / key
    folder.mkdir()
    (folder / "events").mkdir()
    job = jobs[key] = e.reserve("train-" + key, ",".join(hosts), len(hosts))
    assert e.inspect(job)[1] == hosts
    identity = dict(job=job, attempt=secrets.token_hex(12))
    if profile:
        emit(folder / "domain.json", dict(
            world_size=2, groups=[dict(axis="DP", comm_hash="bade123456781234", ranks=[0, 1])],
        ))
        options = dict(engine="tcp", epoch=0, updates=416, delay_ms=175, faults=faults, profile=profile)
    else:
        options = dict(tiles=1, context=0, start_ms=cfg["start_ms"])
    emit(folder / "allocation.json", dict(**identity, hosts=hosts, **options))
    emit(folder / "manifest.json", dict(
        **identity, epoch=0, step_receipts=bool(profile),
        checkpoint=str(folder / "checkpoints") if profile else None,
    ))
    start(folder, "cm", "/ft/tests/manager.py" if profile else "/ft/tests/cm_live.py")
    if not profile:
        start(folder, "agent", "/ft/runtime/agent.py")
    return folder


def run(complete, state, nodes, reviews):
    e.isolate()
    profile = read(Path("/result/calibrate/measured.json"))["profile"]
    # No timing estimate or selected target is passed by the driver.
    a = launch("a", ["v0001", "v0002"], profile, 2)
    other = launch("e", ["v0003", "v0004"], profile, 1)
    c = launch("c", ["v0005", "v0006", "v0007"])
    h = launch("h", ["v0008", "v0009", "v0010"])
    checks = [inv.check(n) for n in ("v0011", "v0012", "v0013")]
    until(lambda: all((d / "startup.json").exists() for d in (c,h)) and
          all((d / f"ready-{r}.json").exists() for d in (a,other) for r in (0,1)))
    stamp("start", jobs={k: state(j) for k,j in jobs.items()})
    begin = time.monotonic_ns()
    for folder in (Path.cwd(), a, other, c, h):
        emit(folder / "window.json", dict(start_ns=begin, end_ns=begin+21_000_000_000))
    until(lambda: time.monotonic_ns() >= begin + 3_000_000_000)
    # Submit low-tier first. Both minimum requests and both optional
    # requests must actually coexist before the first health result.
    for d in (c,h):
        emit(d / "interrupt", 1)
        until(lambda: alert(d), 15)
        inject(d)
        until(lambda: (state(jobs[d.name])["Comment"] or "").startswith("QUEUED:"), 12)
        stamp("interrupt_queued", key=d.name)
    until(lambda: all((state(jobs[k])["Comment"] or "").startswith("QUEUED:") for k in jobs), 18)
    stamp("waiting", jobs={k: state(j) for k,j in jobs.items()})
    for check in checks:
        assert inv.inspect(check.name)
        check.report("PASS")
        stamp("pass", node=check.name, generation=check.generation)

    finished = set()
    inspected = set()

    def progress():
        for k in jobs:
            if k in finished:
                continue
            processes = [child for name,child in children.items() if name.startswith(k)]
            if processes and all(p.poll()==0 for p in processes):
                complete(k)
                finished.add(k)
        e.run("scontrol", "update", "NodeName=v0013", "Comment=SOP2:PULSE")
        listing = nodes()
        for name, node in listing.items():
            if node.get("Comment") != "SOP2/SUSPECT/0":
                continue
            if not inv.inspect(name):
                current = inv.state(name)
                stamp("return_blocked", node=name, state=current["State"], used=current["GresUsed"])
                raise RuntimeError(f"busy return {name} {current['State']} {current['GresUsed']}")
            check = inv.check(name)
            assert inv.inspect(name)
            check.report("PASS")
            stamp("return_pass", node=name, generation=check.generation,
                  state=node["State"], used=node["GresUsed"])
        for event in reviews():
            assert event["result"] == "READY"
            if event["ticket"] in inspected:
                continue
            inspected.add(event["ticket"])
            row=event["sample"]
            stamp("return_pass", node=event["node"], generation=row["generation"],
                  state=row["state"], used=row["used"], ticket=event["ticket"])
        if len(finished) == len(jobs) and all(state(j)["JobState"]=="COMPLETED" for j in jobs.values()):
            managed = {n:x.get("Comment") for n,x in listing.items() if x.get("Comment","").startswith("SOP2/")}
            if inspected and managed and all(v.split("/")[:3]==["SOP2","READY","0"] for v in managed.values()):
                used = {n:x["GresUsed"].split("(")[0] for n,x in listing.items()}
                stamp("closed", managed=managed, jobs={k:state(j) for k,j in jobs.items()}, used=used)
                assert set(used.values()) == {"gpu:0"}, used
                return True
        time.sleep(0.12)
        return False

    until(progress, 145)
