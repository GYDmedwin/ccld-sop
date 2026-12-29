"""Exercise inspection with an actual private Slurm. All device findings are simulated."""

from functools import partial
from pathlib import Path
import os, secrets, subprocess, sys, time

from base_work import a, children, e, emit, inv, jobs, read, stamp, start, until
from adapters.metastack.health import notify_inbox, review_return, vacant

out = Path(os.environ["OUT"])
source, standby = "v0002", "v0003"


class Detector:
    """Site-side virtual link state. No physical device reads or changes."""

    def __init__(self):
        self.samples = []

    def check_device(self, name, kind, device):
        assert (name,kind,device)==(source,"port_error","sim_rdma0:1")
        return read(Path("virtual-port.json"))["link"]=="up"

    def run_nhc(self, path):
        assert Path(path).read_text().splitlines() == [source]
        assert vacant(inv.state(source))
        link = read(Path("virtual-port.json"))["link"]
        self.samples.append(link)
        if link == "unreachable":
            raise TimeoutError("controlled probe timeout")
        assert link in ("up", "down")
        return ([source], [], True) if link == "up" else ([], [source], True)


def snapshot():
    node = inv.state(source)
    return {k: node.get(k) for k in ("State", "Comment", "GresUsed", "Reason")}


def run(order, complete):
    a.mkdir()
    (a / "events").mkdir()
    hosts = ["v0001", source]
    job = jobs["a"] = e.reserve("train-a", ",".join(hosts), 2)
    assert e.inspect(job)[1] == hosts
    ident = dict(job=job, attempt=secrets.token_hex(12), epoch=0)
    emit(
        a / "manifest.json",
        dict(**ident, step_receipts=True, checkpoint=str(a / "checkpoints")),
    )
    emit(
        a / "domain.json",
        dict(
            world_size=2,
            groups=[dict(axis="DP", comm_hash="bade123456781234", ranks=[0, 1])],
        ),
    )
    emit(
        a / "allocation.json",
        dict(
            **ident,
            hosts=hosts,
            engine="tcp",
            order=order,
            updates=192,
            delay_ms=130,
            profile=read(Path("/result/calibrate/measured.json"))["profile"],
        ),
    )
    check = inv.check(standby)
    start(a, "cm", "/ft/tests/manager.py")
    until(lambda: all((a / f"ready-{r}.json").exists() for r in (0, 1)))
    if order != "queued":
        assert inv.inspect(standby)
        check.report("PASS")
    emit(Path("window.json"), {})
    emit(a / "window.json", {})
    detector = Detector()
    inbox = out / "operator"
    send = partial(notify_inbox, inbox)
    until(lambda: (a / "referral.json").is_file())
    ticket = read(a / "referral.json")["review"]["ticket"]
    initial = snapshot()
    assert ticket in initial["Comment"] and initial["State"] == "ALLOCATED", initial
    assert review_return(e, detector, source, send) == "busy" and not detector.samples
    stale = initial["Comment"].split("/")[2]
    stamp("in_use", node=initial, members=e.inspect(job)[1])
    if order == "queued":
        until(lambda: '"refresh"' in (a / "capacity.jsonl").read_text())
        assert inv.inspect(standby)
        check.report("PASS")

    def returned():
        inv.report(source, "PULSE")
        node = snapshot()
        return vacant(node) and node["Comment"].startswith("SOP2/SUSPECT/")

    until(returned)
    assert e.inspect(job)[1] == ["v0001", standby]
    assert inv.state(standby)["Comment"] == "SOP2/VERIFIED/" + job
    assert ticket in snapshot()["Comment"]
    stamp("returned", node=snapshot(), members=e.inspect(job)[1])
    if order == "delivered":
        e.run(
            "scontrol",
            "update",
            "NodeName=" + source,
            "State=DRAIN",
            "Reason=independent-maintenance",
        )
    # Missing data must not consume the round. Repeat once to test de-duplication.
    emit(Path("virtual-port.json"), dict(link="unreachable"))
    for _ in range(2):
        assert review_return(e, detector, source, send) == "unknown"
    current = snapshot()
    assert current["Comment"].split("/")[2] != stale
    assert current["State"] == ("IDLE+DRAIN" if order == "delivered" else "IDLE")
    try:
        inv.report(source, "RESULT:" + stale + ":PASS")
    except RuntimeError:
        assert snapshot()["Comment"] == current["Comment"]
    else:
        raise AssertionError("stale evidence was accepted")
    stamp("unknown", node=current, stale_rejected=True)
    fault = order != "before"
    emit(Path("virtual-port.json"), dict(link="down" if fault else "up"))
    result = review_return(e, detector, source, send)
    assert result == ("QUARANTINED" if fault else "NORMAL")
    if fault:
        assert review_return(e, detector, source, send) == result
        held = snapshot()
        reason = "independent-maintenance" if order == "delivered" else "sop-" + ticket
        assert held["State"] == "IDLE+DRAIN" and held["Reason"] == reason, held
        assert not inv.inspect(source)
        stamp("isolated", node=held)
        try:
            e.reserve("blocked", source, 1)
        except RuntimeError:
            assert not e.run("squeue", "-h", "-n", "blocked", "-o", "%i")
        else:
            raise AssertionError("quarantined source admitted")
        stamp("denied", node=snapshot())
    # A separate, local recipient reads the durable notices and acknowledges them.
    subprocess.run(
        [sys.executable, "-B", "/ft/tests/receiver.py", str(inbox), ticket],
        check=True,
        timeout=8,
    )
    receipt = read(out / "received.json")
    assert sorted(receipt) == (["QUARANTINED", "unknown"] if fault else ["unknown"])
    stamp("received", receipt=receipt)
    if fault:
        emit(Path("virtual-port.json"), dict(link="up"))
        assert review_return(e, detector, source, send, repaired=True) == "NORMAL"
        after = snapshot()
        assert after["State"] == "IDLE+DRAIN" and after["Reason"] == reason
        stamp("retested", node=after)
        if order != "delivered":
            # Simulate a site operator clearing only this test's own drain.
            assert snapshot()["Reason"] == "sop-" + ticket
            e.run("scontrol", "update", "NodeName=" + source, "State=UNDRAIN")
            until(lambda: inv.inspect(source))
    final = snapshot()
    assert final["Comment"].startswith("SOP2/NORMAL/0/" + ticket)
    if order != "delivered":
        jobs["b"] = e.reserve("normal-b", source, 1)
        assert e.inspect(jobs["b"])[1] == [source]
        stamp("reused", node=snapshot())
        complete("b")
    until(lambda: children["acm"].poll() == 0)
    complete("a")
    until(lambda: not e.run("squeue", "-h", "-o", "%i"))
    # End the replacement allocation, then count a standby refill only
    # after the independent pool recheck (distinct from source NORMAL).
    until(lambda: inv.report(standby, "PULSE") == "SOP2/SUSPECT/0")
    fresh = inv.check(standby)
    assert inv.inspect(standby) and fresh.ticket is None
    assert fresh.report("PASS") == "SOP2/READY/0"
    stamp(
        "done",
        order=order,
        final=final,
        samples=detector.samples,
        standby=inv.state(standby)["Comment"],
    )
