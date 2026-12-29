"""Live CM with two generations of real Megatron workers and a private Slurm port."""

from dataclasses import replace
from pathlib import Path
import json, logging, os, time

from nodes import get, put, HOSTS, SHARED, ATTEMPT, PortUnavailable
from controller import Client, ALL

LOCAL = Path.cwd() / "bridge"
LOG = Path.cwd() / "result"
ORIGINAL = LOG / "auto1"
NEW = LOG / "resume1"
NAME = dict(zip(HOSTS, ALL))
HOST = dict(zip(ALL, HOSTS))


def trace(event, **fields):
    row = dict(event=event, mono=time.monotonic_ns(), wall=time.time_ns(), **fields)
    with (LOG / "chain.jsonl").open("a") as f:
        print(json.dumps(row), file=f)
    print(event, row["mono"], str(fields)[:230], flush=True)


def decide_at_gate(root, status):
    # Originates in the live endpoint collector. Match all pairs with the CM's
    # independent pass over the raw records before offering a plan to the runner.
    assert root == ORIGINAL and status["performance"] == "observed"
    put(
        LOCAL / "observation",
        step=status["common"],
        communication=status["communication"],
        connections=[x["connection"] for x in status["repairs"]],
    )
    return get(LOCAL / "approved", 72)["plan"]


def verify_at_gate(root):
    assert root == NEW
    request = os.environ["HYBRID_REQUEST"]
    put(LOCAL / "first", request=request)
    return get(LOCAL / "committed", 72)["request"] == request


def read(path):
    return json.loads(path.read_text())


class HostPort:
    """Translate only names. No speculative insertion of a standby."""

    requires_executor = True
    supports_impacts = True
    supports_assistance = True
    async_readback = False
    devices_per_host = 8

    def __init__(self, client):
        self.client = client
        # Reports contain no physical host list to translate.
        self.scope = client.scope
        self.report_impact = client.report_impact
        self.report_assistance = client.report_assistance

    device_reviews = True

    def refer(self, name, owned, ticket, finding=None):
        hint = (finding,) if finding else ()
        return self.client.refer(NAME[name], [NAME[h] for h in owned], ticket, *hint)

    def disposition(self, name, ticket):
        return self.client.disposition(NAME[name], ticket)

    def request(self, r):
        return replace(r, retained=tuple(NAME[n] for n in r.retained))

    def submit(self, r, budget_ms):
        return self.client.submit(self.request(r), budget_ms)

    def withdraw_need(self, r, receipt):
        if receipt is not None:
            receipt = dict(
                receipt,
                new_host=NAME[receipt["new_host"]],
                allocation=[NAME[h] for h in receipt["allocation"]],
            )
        return self.client.withdraw_need(self.request(r), receipt)

    def quote(self, r):
        req = self.request(r)
        price = self.client.quote(req)
        assert price.request == req
        return replace(price, request=r, candidate=HOST.get(price.candidate))

    def move(self, r, source, work, budget_ms):
        return self.client.move(self.request(r), NAME[source], work, budget_ms)

    def status(self, r):
        return self.client.status(self.request(r))

    def cancel(self, r):
        return self.client.cancel(self.request(r))

    @staticmethod
    def physical_receipt(reply):
        if reply and reply.get("allocation"):
            reply = dict(reply, allocation=[HOST[x] for x in reply["allocation"]])
        if reply and reply["status"] == "DELIVERED":
            reply = dict(reply, new_host=HOST[reply["new_host"]])
        return reply

    def readback(self):
        reply = self.physical_receipt(self.client.readback())
        if reply and reply["status"] == "DELIVERED":
            if self.async_readback:
                self.delay_reply(reply)
            trace("delivered", receipt=reply)
        return reply

    def reconcile(self, r, nodes):
        return self.client.reconcile(self.request(r), [NAME[h] for h in nodes])

    def acknowledge(self, plan):
        result = self.client.acknowledge(
            dict(
                plan, rank_to_host={i: NAME[h] for i, h in plan["rank_to_host"].items()}
            )
        )
        trace("acknowledged", reply=result)
        return result

    def release(self, r, node, keep):
        ret = self.client.release(self.request(r), NAME[node], [NAME[h] for h in keep])
        assert sorted(self.client.nodes()) == sorted(NAME[h] for h in keep)
        trace("released", source=node, kept=keep)
        return ret


class StreamPort(HostPort):
    """The private site can finish its check late or deliver a late reply."""

    async_readback = True
    supports_delivery_lookup = True

    def lookup_delivery(self, req):
        if time.monotonic() < getattr(self, "lookup_unavailable_until", 0):
            trace("lookup_unavailable", request=req.request_id)
            return None
        reply = self.physical_receipt(self.client.lookup_delivery(self.request(req)))
        if reply:
            trace("delivery_checked", receipt=reply)
        return reply

    def __init__(self, client):
        super().__init__(client)
        self.first_request = None
        self.returned = False

    def ready_due(self):
        return (
            self.first_request is not None
            and time.monotonic() - self.first_request
            >= int(os.environ["HG_READY_AFTER"])
        )

    def move(self, r, source, work, budget_ms):
        result = super().move(r, source, work, budget_ms)
        if self.first_request is None:
            self.first_request = time.monotonic()
        return result

    def delay_reply(self, reply):
        delay = int(os.environ["HG_REPLY_DELAY"])
        if delay:
            # Controlled loss of the independent observation path. Neither
            # delay changes allocation, training evidence or the job policy.
            outage = int(os.environ.get("HG_LOOKUP_OUTAGE", "0"))
            self.lookup_unavailable_until = time.monotonic() + outage
            trace("reply_in_transit", request=reply["request"], delay=delay, outage=outage)
            time.sleep(delay)

    def release(self, r, node, keep):
        result = super().release(r, node, keep)
        self.returned = node == HOSTS[2]
        return result


class Agents:
    def __init__(self):
        self.next = {h: 0 for h in HOSTS}

    def send(self, h, op, **kw):
        i = self.next[h]
        self.next[h] += 1
        k = HOSTS.index(h)
        put(SHARED / f"in-{k}-{i}", host=h, index=i, op=op, **kw)
        return (h, k, i, op)

    def collect(self, key, timeout):
        h, k, i, op = key
        reply = get(SHARED / f"out-{k}-{i}", timeout)
        assert (reply["host"], reply["index"], reply["op"]) == (h, i, op)
        return reply

    def probe(self, h, ticket):
        item = self.collect(self.send(h, "probe", ticket=ticket), 22)
        if item["ticket"] != ticket:
            raise ValueError("stale probe")
        if "failed_port" in item:
            raise PortUnavailable(item["failed_port"])
        assert item["reading"]["kfd"] == 0
        return item["reading"]

    def start(self, client, placement, epoch, request, checkpoint=None):
        assert placement[0] == HOSTS[0] and len(placement) == 2
        actual = client.nodes()
        assert set(NAME[h] for h in placement) <= set(actual)
        if not epoch:
            assert actual == list(ALL[:2])
        trace(
            "start",
            placement=placement,
            epoch=epoch,
            request=request,
            authorized=actual,
            **({"checkpoint": checkpoint} if checkpoint is not None else {}),
        )
        return [
            self.send(
                h,
                "train",
                placement=placement,
                epoch=epoch,
                request=request,
                **({"checkpoint": checkpoint} if checkpoint is not None else {}),
            )
            for h in placement
        ]


def inspect_free(c, agents, h, ticket=None):
    node = NAME[h]
    if ticket is None:
        ticket = c.check(node)
        trace("inspection", node=h, round=ticket)
    try:
        data = agents.probe(h, ticket)
    except PortUnavailable:
        c.result(node, ticket, False)
        raise
    except Exception:
        # Do not turn loss of the probe itself into hardware evidence.
        trace("inspection_unknown", node=h, round=ticket)
        raise
    result = c.result(node, ticket, True)
    assert result.startswith("SOP2/NORMAL/0/") or result in (
        "SOP2/READY/0", "SOP2/LEASED/" + str(c.ready()["job"])
    )
    trace("ready", node=h, round=ticket, reading=data, reply=result)


def checkpoint_event(m, kind, step):
    from live import Event, EventType

    i = m.ctx.sop_inbox
    m.event_bus.publish(
        Event(
            EventType.LOG_MONITOR,
            dict(**i.binding, type=kind, iteration=step, path=str(i.view.checkpoint)),
        )
    )


def snapshots(root, event, step=89):
    out = {}
    for r in range(16):
        (row,) = [
            v
            for v in map(
                json.loads, (root / f"worker-{r}.jsonl").read_text().splitlines()
            )
            if v["event"] == event and v["step"] == step
        ]
        assert row["step"] == step and row["rank"] == r
        out[r] = (row["model"], row["adamw"])
    return out


def site_for(c, agents):
    from live import Step

    class Site(Step):
        def normal_nodes(self):
            return [HOST[x] for x in c.nodes()]

        def backup_nodes(self):
            return [h for h in self.normal_nodes() if h not in HOSTS[:2]]

        def allocate_nodes(self, hosts, required_count):
            from types import SimpleNamespace

            return SimpleNamespace(healthy_nodes=hosts, rejected_nodes=[])

        def get_job_nodes(self, verbose=False):
            valid, external = super().get_job_nodes()
            self.owned = self.normal_nodes()
            return valid and set(self.owned) <= set(external), self.owned

        def run_nhc(self, path):
            nodes = Path(path).read_text().splitlines()
            if set(self.owned) != set(nodes) or set(self.checked) != set(HOSTS):
                return [], [], False
            for h in self.backup_nodes():
                reading = agents.probe(h, "grant")
                trace(
                    "checked_grant",
                    node=h,
                    reading=reading,
                    step=self.record,
                    allocation=self.owned,
                )
            return nodes, [], True

    return Site(HOSTS)


def observe_progress(m, request, original):
    from live import tick
    from cluster_manager.runtime.sop import atomic_json

    p = m.ctx.sop_planner
    observer = p.inbox._transport_health
    reference = original["reference"]["step_ms"]
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline and not p.view.exits:
        plan, _ = tick(m)
        h = p.last_health
        if h.get("performance") == "observed" and p.last_coverage["valid"]:
            # Same fixed work per step, same order and hardware class. Compare
            # two complete windows to the old healthy baseline, not the slowdown.
            w = h["windows"][-2:]
            assert len(w) == 2 and w[0]["first"] > p.view.loaded
            assert all(
                x["seq"] == 128 and x["microbatches"] == 2
                for x in observer.layouts.values()
            )
            loss = [1 - reference / x["step_ms"] for x in w]
            record = dict(
                request=request,
                plan=plan,
                health=h,
                coverage=p.last_coverage,
                previous_reference_ms=reference,
                threshold=observer.threshold,
                loss=loss,
                within_reference=max(loss) < observer.threshold,
            )
            atomic_json(NEW / "post-handoff.json", record)
            trace(
                "post_handoff",
                request=request,
                step=h["common"],
                plan=plan["action"],
                training=h["training"],
                loss=loss,
                within_reference=record["within_reference"],
            )
            return
        time.sleep(0.25)
    trace(
        "post_handoff_missing", request=request, plan=p.previous, health=p.last_health
    )


def probe_negative(s, c, job, report, fault):
    # After releasing the training gate, independently test the native scheduler
    # with the real work that CM declined to submit. Never claim an offer here.
    import secrets
    from ccld_sop.capacity import Request
    from ccld_sop.opportunity import Work

    assert not s.move and not s.grant and c.nodes() == list(ALL[:2])
    req = Request(
        str(job), ATTEMPT, 0, secrets.token_hex(8), 89, 0, 1, tuple(HOSTS[:2])
    )
    work = Work.from_estimate(89, report)
    trace("comparison_request", request=req.request_id)
    s.port.move(req, fault, work, 30000)
    status = s.port.status(req)
    trace("comparison_result", request=req.request_id, status=status)
    s.port.cancel(req)
    assert c.nodes() == list(ALL[:2])


def manage(c, agents, job, ticket=None):
    from live import manager, tick
    from adapters.sharing import Sharing
    from boundary import BoundaryHealth
    from cluster_manager.runtime.sop import atomic_json
    from adapters.checkpoints import distinct

    site = site_for(c, agents)
    active = agents.start(c, HOSTS[:2], 0, None)
    streaming = os.environ["HG_ARM"] == "stream"
    if streaming:
        import stream

        deadline = time.monotonic() + 140
        while not (ORIGINAL / "worker-0.jsonl").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("workers did not register")
            time.sleep(0.1)
    else:
        obs = get(LOCAL / "observation", 185)
        trace("ccld", report=obs)
    m = manager(ORIGINAL, site)
    arm, steps = os.environ["HG_ARM"], int(os.environ["WORK"])
    # The managed arm exercises only the manager's own requests. The legacy
    # auto arm also runs a scheduler probe after a negative decision.
    assert (
        arm in {"auto", "managed", "stream", "stay", "truncate"} and 128 <= steps <= 800
    )
    # A truncated positive control uses the ordinary 800-step request and
    # runs only its first N updates. Its decision is never scored as an N-step choice.
    if arm == "truncate":
        assert steps < 800
        m.log_monitor.train_samples = (89 + 800) * 4
    trace(
        "experiment",
        arm=arm,
        remaining=steps,
        policy_budget=m.log_monitor.train_samples // 4 - 89,
        **(
            dict(
                save_every=int(os.environ["HG_SAVE_EVERY"]),
                ready_delay=int(os.environ["HG_READY_AFTER"]),
                reply_delay=int(os.environ["HG_REPLY_DELAY"]),
            )
            if streaming
            else {}
        ),
    )
    p = m.ctx.sop_planner
    assert (
        p.inbox.binding == dict(attempt=ATTEMPT, epoch=0)
        and not (ORIGINAL / "switch-offer.json").exists()
    )
    if streaming:
        health = stream.begin(m, checkpoint_event, trace)
    else:
        p.inbox._transport_health = BoundaryHealth.from_command(p)
        assert len(list((p.view.checkpoint / "iter_0000089").glob("*.pt"))) == 8
        saved = snapshots(ORIGINAL, "saved")
        checkpoint_event(m, "checkpoint_saved", 89)
        plan, _ = tick(m)
        health = p.last_health
        assert (
            health["common"] == obs["step"] == 89
            and health["performance"] == "observed"
        )
        assert (
            health["communication"] == obs["communication"]
            and [x["connection"] for x in health["repairs"]] == obs["connections"]
        )
        assert health["transport"] == "frames_repaired" and p.view.candidate() == 89
    (fault,) = {p.view.instances[x["fault_rank"]]["host"] for x in health["repairs"]}
    (rail,) = {x["primary"] for x in health["repairs"]}
    assert all(p.view.instances[i]["host"] == HOSTS[i // 8] for i in range(16))
    trace(
        "assess",
        source=fault,
        affected=health["affected_dp"],
        grade=health["training"],
        coverage=p.last_coverage,
    )
    # Same device class, workload, rail and process topology as the one-side
    # calibration. No grant, decision or throughput target in the history.
    profile = dict(
        profile=f"rail{rail}", bottleneck_host=fault, history=read(Path("prior.json"))
    )
    s = Sharing(
        p,
        StreamPort(c) if streaming else HostPort(c),
        job,
        profile=profile,
        budget_ms=110000 if streaming else 30000,
    )
    new_workers = []
    new = None

    def retire(a):
        nonlocal saved
        assert (
            p.previous["request"] == a["request"]
            and a["checkpoint"] == p.view.candidate()
        )
        if streaming:
            saved = p.inbox._transport_health.saved[a["checkpoint"]]
        assert all(h in HOSTS for h in a["hosts"])
        plan, report = p.previous, p.last_benefit
        atomic_json(
            ORIGINAL / "sealed.json",
            dict(
                plan=plan,
                benefit=report,
                health=p.last_health,
                source=fault,
                grant=s.grant,
                outer=site.record,
                profile=profile,
            ),
        )
        trace("cm_choice", plan=plan, benefit=report)
        if streaming:
            atomic_json(
                ORIGINAL / "switch.json",
                dict(
                    attempt=ATTEMPT,
                    epoch=0,
                    request=a["request"],
                    checkpoint=a["checkpoint"],
                ),
            )
        else:
            put(LOCAL / "approved", plan=p.previous)
        joined = [agents.collect(key, 55) for key in active]
        ids = [x for result in joined for x in result["instances"]]
        assert len(set(ids)) == 16
        trace("fenced", request=a["request"], instances=ids)
        return ids

    def launch(a):
        nonlocal new
        placement = list(distinct(a["hosts"]))
        assert a["epoch"] == 1 and a["checkpoint"] == p.view.candidate()
        assert placement == [
            s.grant["new_host"] if h == s.source else h for h in HOSTS[:2]
        ]
        new_workers.extend(
            agents.start(
                c,
                placement,
                a["epoch"],
                a["request"],
                a["checkpoint"] if streaming else None,
            )
        )
        msg = get(LOCAL / "first", 155)
        proof = read(NEW / "restart-evidence.json")
        assert (
            msg["request"] == proof["request"] == a["request"]
            and proof["attempt"] == a["attempt"]
        )
        hashes = {v["rank"]: (v["model"], v["adamw"]) for v in proof["ranks"]}
        assert hashes == saved == snapshots(NEW, "loaded", a["checkpoint"])
        new = manager(NEW, site)
        new.ctx.sop_inbox._transport_health = BoundaryHealth()
        checkpoint_event(new, "checkpoint_loaded", proof["checkpoint"])
        resumed, _ = tick(new)
        inbox = new.ctx.sop_inbox
        atomic_json(NEW / "first-plan.json", resumed)
        trace(
            "common",
            request=a["request"],
            step=inbox.view.steps.updated,
            loaded=inbox.view.loaded,
            hashes=len(hashes),
        )
        return proof["request"], inbox, hashes

    try:
        s.bind_checkpoint(retire, launch)
        s.enable_execution()
        if streaming:
            plan = stream.follow(
                m,
                s,
                announce=checkpoint_event,
                inspect=lambda t: inspect_free(c, agents, HOSTS[2], t),
                trace=trace,
                ticket=ticket,
                total=89 + steps,
            )
            if plan is None:
                for key in active:
                    agents.collect(key, 55)
                assert c.nodes() == list(ALL[:2])
                trace(
                    "continued", plan=p.previous, common=p.updated, allocation=c.nodes()
                )
                return
        else:
            deadline = time.monotonic() + 43
            last = None
            while time.monotonic() < deadline:
                plan, _ = tick(m)
                report = p.last_benefit or {}
                key = (plan["action"], report.get("verdict"), s.stage)
                if key != last:
                    trace("planning", state=key, reason=plan["reason"], benefit=report)
                    last = key
                if arm == "stay" and s.move and not s.grant:
                    # An experimental veto can withdraw an unused lease only. The
                    # driver cannot create a grant, override an ACK or force a swap.
                    assert (
                        plan["action"] == "CONTINUE"
                        and report["verdict"] == "optional_gain"
                    )
                    status = s.port.status(s.move)
                    assert status in ("OFFER", "QUEUED")
                    trace("veto", request=s.move.request_id, status=status)
                    s.cancel("paired_stay")
                    assert c.nodes() == list(ALL[:2])
                if s.approval:
                    assert (
                        plan["action"] == "REPLACE"
                        and s.grant
                        and plan["request"] == s.grant["request"]
                    )
                    break
                if not (s.pending or s.move):
                    if plan["action"] != "CONTINUE":
                        raise ValueError((plan, report))
                    assert not s.grant and not s.hold
                    atomic_json(
                        ORIGINAL / "sealed.json",
                        dict(
                            plan=plan,
                            benefit=report,
                            health=health,
                            source=fault,
                            grant=None,
                            profile=profile,
                        ),
                    )
                    trace("cm_choice", plan=plan, benefit=report)
                    put(LOCAL / "approved", plan=plan)
                    if arm == "auto" and report.get("verdict") in (
                        "too_late",
                        "no_robust_gain",
                    ):
                        probe_negative(s, c, job, report, fault)
                    for key in active:
                        agents.collect(key, 250)
                    trace("continued", plan=plan, benefit=report)
                    return
                time.sleep(0.035)
            else:
                raise TimeoutError("allocation still pending")
        if not s.proof or s.proof["request"] != plan["request"]:
            raise RuntimeError("unconfirmed handoff")
        put(LOCAL / "committed", request=plan["request"])
        inspect_free(c, agents, s.source)
        # First update permits release. A later measurement checks the effect
        # without blocking training or changing the confirmed allocation.
        observe_progress(new, plan["request"], health)
        for key in new_workers:
            agents.collect(key, 180)
        trace("completed", job=job, request=plan["request"], allocation=c.nodes())
    finally:
        s.close()


def main():
    logging.disable(logging.INFO)
    c = Client(LOCAL)
    agents = Agents()
    init = c.ready()
    trace("initial", map=NAME, private=init)
    assert init["hosts"] == list(ALL[:2]) and init["spare"] == ALL[2]
    job = init["job"]
    try:
        c.bind(ATTEMPT, 0)
        ticket = None
        if os.environ["HG_ARM"] == "stream" and int(os.environ["HG_READY_AFTER"]):
            ticket = c.check(ALL[2])
            trace("inspection", node=HOSTS[2], round=ticket)
        else:
            inspect_free(c, agents, HOSTS[2])
        manage(c, agents, job, ticket)
        for h in HOSTS:
            agents.collect(agents.send(h, "end"), 10)
    finally:
        trace("closing")
        c.close()


if __name__ == "__main__":
    main()
