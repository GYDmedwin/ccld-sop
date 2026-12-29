"""File bridge for one private MetaStack job. No shell or generic command RPC.

The controller sees only v0001..v0003. The outer supervisor is responsible for
checking the mapping to physical hosts and returning each physical probe result.
"""

from dataclasses import asdict
import json
import os
from pathlib import Path
import secrets
import time

ACTIVE = ("v0001", "v0002")
SPARE = "v0003"
ALL = (*ACTIVE, SPARE)


def _write(path, payload):
    tmp = path.with_suffix(".tmp")
    with tmp.open("x") as stream:
        json.dump(payload, stream, allow_nan=False)
    tmp.replace(path)


def _request(data):
    from ccld_sop.capacity import Request

    req = Request(**dict(data, retained=tuple(data["retained"])))
    if req.target != 1 or (
        (req.minimum and not (len(req.retained) == 1 and req.retained[0] in ACTIVE))
        or (not req.minimum and req.retained != ACTIVE)
    ):
        raise ValueError("unexpected initial membership")
    return req


class Client:
    """Use the Shared API with virtual node names. Safe across CM processes."""

    requires_executor = True
    devices_per_host = 8

    def __init__(self, bridge):
        self.root = Path(bridge)

    def _wait(self, file, timeout):
        deadline = time.monotonic() + timeout
        path = self.root / file
        while not path.exists():
            status = self.root / "exit"
            if status.is_file():
                # The final reply and the wrapper's exit marker can both
                # appear between reads. A completed reply takes precedence.
                if path.exists():
                    break
                raise RuntimeError(
                    f"controller exited {status.read_text().strip()} before {file}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(file)
            time.sleep(0.01)
        return json.loads(path.read_text())

    def ready(self, timeout=160):
        return self._wait("ready.json", timeout)

    def _rpc(self, op, *args):
        run = self.ready()["run"]
        if (self.root / "exit").exists():
            raise RuntimeError("controller already exited")
        key = secrets.token_hex(16)
        _write(self.root / (key + ".req"), dict(run=run, op=op, args=args))
        answer = self._wait(key + ".reply", 35)
        if answer["run"] != run or answer["op"] != op:
            raise ValueError("foreign reply")
        if "error" in answer:
            raise RuntimeError(answer["error"])
        return answer["result"]

    def bind(self, attempt, epoch=0):
        self.scope = tuple(self._rpc("bind", attempt, epoch))
        return self.scope

    def report_impact(self, row):
        return self._rpc("impact", asdict(row))

    def report_assistance(self, row):
        return self._rpc("assistance", asdict(row))

    def refer(self, name, owned, ticket, finding=None):
        hint = (finding,) if finding else ()
        return self._rpc("refer", name, sorted(owned), ticket, *hint)

    def disposition(self, name, ticket):
        return self._rpc("disposition", name, ticket)

    def nodes(self):
        return self._rpc("nodes")

    def inspect(self):
        return tuple(self._rpc("inspect"))

    def show(self, name):
        return self._rpc("show", name)

    def check(self, name):
        return self._rpc("check", name)

    def result(self, name, generation, passed):
        return self._rpc("result", name, generation, passed)

    def quote(self, request):
        from ccld_sop.capacity import Quote

        result = self._rpc("quote", asdict(request))
        return Quote(**dict(result, request=_request(result["request"])))

    def submit(self, req, budget_ms):
        return self._rpc("submit", asdict(req), budget_ms)

    def withdraw_need(self, req, receipt):
        return self._rpc("withdraw_need", asdict(req), receipt)

    def move(self, req, source, work, budget_ms):
        # Match the CM's capacity record. A single-price controller has no
        # typical fields. Preserve explicit zeros and every supplied estimate.
        price = {k: v for k, v in asdict(work).items() if v is not None}
        return self._rpc("move", asdict(req), source, price, budget_ms)

    def status(self, req):
        return self._rpc("status", asdict(req))

    def cancel(self, req):
        return self._rpc("cancel", asdict(req))

    def readback(self):
        return self._rpc("readback")

    def lookup_delivery(self, req):
        return self._rpc("lookup_delivery", asdict(req))

    def reconcile(self, request, allocation):
        return self._rpc("reconcile", asdict(request), allocation)

    def acknowledge(self, plan):
        return self._rpc("acknowledge", plan)

    def release(self, req, host, keep):
        return self._rpc("release", asdict(req), host, keep)

    def close(self):
        return self._rpc("close")


def _serve():
    import expand
    import inventory
    from cluster_manager.node_management.slurm_manager import SlurmMgr
    from adapters.metastack.shared import Shared
    from adapters.metastack.incidents import IncidentDesk, SiteInbox
    from ccld_sop.opportunity import Work

    expand.isolate()
    expand.gpu = True
    if any(
        os.environ.get(k) != v
        for k, v in {
            "SOP_POLICY": "unified",
            "SOP_RESERVED": "1",
            "SOP_PROTECT": "0",
            "CLUSTER_SCHEDULE": "SLURM",
        }.items()
    ):
        raise RuntimeError("wrong private scheduler configuration")
    root = Path("/bridge")
    run = secrets.token_hex(16)
    name = "hybrid"
    job = expand.reserve(name, ",".join(ACTIVE), 2)
    client = SlurmMgr(name, "", str(Path.cwd() / "hosts"), job)
    state, members = expand.inspect(job)
    ok, listed = client.get_job_nodes(verbose=False)
    if (
        not ok
        or client.current_job_id != job
        or listed != members
        or members != list(ACTIVE)
        or state["JobState"] != "RUNNING"
        or state["JobName"] != name
        or state["Restarts"] != "0"
    ):
        raise ValueError("incorrect initial allocation")
    for n in ACTIVE:
        x = inventory.state(n)
        if x["State"] != "ALLOCATED" or x["GresUsed"].split("(")[0] != "gpu:8":
            raise ValueError("incomplete initial allocation")
    if not inventory.inspect(SPARE):
        raise ValueError("standby is occupied")
    info = dict(run=run, job=job, hosts=members, spare=SPARE)
    _write(Path("/result/initial.json"), dict(info, state=state))
    _write(root / "ready.json", info)
    port = None
    rounds = {}
    current = None

    desk = IncidentDesk(Path("/result/site"))
    inbox = SiteInbox(expand, Path("/result/site/inbox"))
    last_impact = None
    prior = None

    def notify():
        desk.poll(Path("ctld.log"))
        desk.deliver(inbox)
        _write(Path("/result/site/status.json"), desk.status(job))

    def dispatch(op, args):
        nonlocal port, current, prior, last_impact
        if op == "bind":
            attempt, epoch = args
            if not attempt or type(epoch) is not int or epoch < 0:
                raise ValueError("bad scope")
            if port is None:
                port = Shared(client, list(ACTIVE), attempt, epoch)
            if port.scope != (job, attempt, epoch):
                # A local restart can change the group, never the parent or
                # its allocation. Do not transfer an open request to a new group.
                if (
                    port.scope != (job, attempt, epoch - 1)
                    or current is not None
                    or port.channel.sent is not None
                ):
                    raise ValueError("scope changed")
                port.channel.verify(ACTIVE)
                # Keep the advisory endpoint only for an already verified action.
                # All capacity messages below still require the live generation.
                prior = port
                port = Shared(client, list(ACTIVE), attempt, epoch)
            return port.scope
        if op == "inspect":
            return expand.inspect(job)
        if op == "nodes":
            detail, owned = expand.inspect(job)
            if detail["JobState"] != "RUNNING" or not set(owned) <= set(ALL):
                raise ValueError("allocation lost")
            if port:
                port.channel.verify(owned)
            return owned
        if op == "close":
            notify()
            final = dict(
                job=expand.inspect(job), nodes={n: inventory.state(n) for n in ALL}
            )
            _write(Path("/result/final.json"), final)
            return final
        if op in ("show", "check", "result"):
            n = args[0]
            if n not in ALL:
                raise ValueError("foreign host")
            if op == "show":
                return inventory.state(n)
            if op == "check":
                # Observe the private native shrink and the controller's
                # release transition before starting the physical review.
                deadline = time.monotonic() + 15
                while True:
                    note = inventory.report(n, "PULSE") or ""
                    referred = len(note.split("/")) in (4, 7)
                    if (
                        inventory.inspect(n, review=referred)
                        and n not in expand.inspect(job)[1]
                    ):
                        if (n == SPARE and current is None) or note.startswith(
                            ("SOP2/SUSPECT/", "SOP2/QUARANTINED/")
                        ):
                            break
                    if time.monotonic() >= deadline:
                        raise TimeoutError("not released for inspection: " + n)
                    time.sleep(0.1)
                rounds[n] = inventory.check(n)
                return rounds[n].generation
            n, gen, passed = args
            if (
                type(gen) is not int
                or type(passed) is not bool
                or n not in rounds
                or rounds[n].generation != gen
                or not inventory.inspect(n, review=bool(rounds[n].ticket))
            ):
                raise ValueError("stale or invalid inspection")
            ticket = rounds[n].ticket
            note = rounds[n].report("PASS" if passed else "FAIL")
            del rounds[n]
            if ticket:
                state = "NORMAL" if passed else "QUARANTINED"
                if (note or "").split("/")[:4] != ["SOP2", state, "0", ticket]:
                    raise ValueError("owner review not confirmed")
                return note
            expected = "SOP2/READY/0" if passed else "SOP2/QUARANTINED/0"
            # The same controller tick can lease the now healthy node to the
            # waiting job. Require the matching live offer, not just a label.
            leased = (
                passed
                and n == SPARE
                and current is not None
                and note == f"SOP2/LEASED/{job}"
                and port.status(current) == "OFFER"
            )
            if note != expected and not leased:
                raise ValueError(f"inspection {gen} not confirmed for {n}: {note}")
            return note
        if not port:
            raise ValueError("unbound")
        if op == "impact":
            from ccld_sop.impact import OperationUpdate

            (row,) = args
            update = OperationUpdate(**row)
            bound = port
            if update.epoch != port.scope[2]:
                if (
                    not prior
                    or not last_impact
                    or last_impact.high_water is None
                    or update.operation != last_impact.operation
                    or update.epoch != last_impact.epoch
                    or update.high_water != last_impact.high_water
                ):
                    raise ValueError("foreign operation report")
                bound = prior
            bound.report_impact(update)
            last_impact = update
            notify()
            return
        if op == "assistance":
            from ccld_sop.impact import AssistanceUpdate

            (row,) = args
            return port.report_assistance(AssistanceUpdate(**row))
        if op in ("refer", "disposition"):
            if args[0] not in ALL:
                raise ValueError("foreign host")
            if op == "disposition":
                return port.disposition(*args)
            name, owned, ticket, *finding = args
            if not set(owned) <= set(ALL):
                raise ValueError("foreign allocation")
            return port.refer(name, owned, ticket, *finding)
        if op == "readback":
            return port.readback()
        if op == "acknowledge":
            (plan,) = args
            if (
                not current
                or plan["request"] != current.request_id
                or plan["mode"] != "replace"
                or set(plan["rank_to_host"].values()) - set(ALL)
            ):
                raise ValueError("unexpected completion")
            return port.acknowledge(plan)
        if op not in (
            "quote",
            "move",
            "status",
            "cancel",
            "reconcile",
            "release",
            "submit",
            "withdraw_need",
            "lookup_delivery",
        ):
            raise ValueError("unknown operation")
        req = _request(args[0])
        if (req.job_id, req.attempt, req.epoch) != port.scope:
            raise ValueError("stale scope")
        if op == "quote":
            return asdict(port.quote(req))
        if op == "submit":
            port.submit(req, args[1])
            current = req
            return
        if op == "reconcile" and current is None and not req.minimum:
            # A same-host restart has no scheduler ticket. Read back the
            # original membership only. Never authorize a new host here.
            if sorted(args[1]) != list(ACTIVE):
                raise ValueError("unverified local placement")
            return port.reconcile(req, args[1])
        if op == "move":
            _, source, work, ms = args
            if source not in ACTIVE:
                raise ValueError("foreign source")
            port.move(req, source, Work(**work), ms)
            current = req
            return
        if req != current:
            raise ValueError("request changed")
        if op == "lookup_delivery":
            return port.lookup_delivery(req)
        if op == "withdraw_need":
            port.withdraw_need(req, args[1])
            current = None
            return
        if op == "status":
            return port.status(req)
        if op == "cancel":
            result = port.cancel(req)
            current = None
            return result
        if op == "reconcile":
            return port.reconcile(req, args[1])
        _, host, keep = args
        if host not in ALL or set(keep) - set(ALL):
            raise ValueError("foreign release")
        return port.release(req, host, keep)

    with Path("/result/rpc.jsonl").open("x", buffering=1) as audit:
        while True:
            for incoming in sorted(root.glob("*.req")):
                # Consume once, including when a caller loses the reply.
                used = incoming.with_suffix(".used")
                incoming.rename(used)
                data = json.loads(used.read_text())
                op = data["op"]
                reply = dict(run=run, op=op)
                before = time.monotonic_ns()
                try:
                    if data["run"] != run:
                        raise ValueError("wrong session")
                    reply["result"] = dispatch(op, data["args"])
                except Exception as exc:
                    reply["error"] = f"{type(exc).__name__}: {exc}"
                print(
                    json.dumps(
                        dict(
                            ticket=incoming.stem,
                            start=before,
                            end=time.monotonic_ns(),
                            args=data["args"],
                            **reply,
                        )
                    ),
                    file=audit,
                )
                _write(incoming.with_suffix(".reply"), reply)
                if op == "close" and "result" in reply:
                    return
            time.sleep(0.006)


if __name__ == "__main__":
    _serve()
