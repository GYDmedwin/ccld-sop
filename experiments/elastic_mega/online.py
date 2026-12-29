"""Exercise the same Job's optional resource path after its first local restart."""

from contextlib import closing
import json
import logging
import os
from pathlib import Path
from statistics import median
import time

from adapters.checkpoints import FencedGroup
from adapters.elastic_return import ReturnToSize
from adapters.megatron_elastic import digest, groups, original_index
from adapters.sharing import Sharing
from controller import ALL, Client
from decision import (
    LOCAL,
    HOSTS,
    NAME,
    HostPort,
    StreamPort,
    trace,
    checkpoint_event,
    inspect_free,
    site_for,
)
from driver import (
    ATTEMPT,
    HOST,
    INDEX,
    ROOT,
    SHARED,
    CONFIG,
    Supervisor,
    write,
    wait,
    read,
    run,
    publish,
    tick,
)
from nodes import probe
from return_history import timing


class Agent(Supervisor):
    def act(self, kind, value):
        if kind == "inspect" and HOST == HOSTS[2]:
            return []
        if kind == "probe":
            if HOST != value:
                return []
            assert not self.children
            for i in range(8):
                try:
                    return [probe()]
                except Exception:
                    if i == 7:
                        raise
                    time.sleep(1)
        if kind == "resume":
            (self.path / "resume_ok").touch()
            return []
        if kind == "retire" and self.path.name == "new":
            assert sorted(x["instance"] for x in self.ready.values()) == sorted(
                instance
                for instance, h in zip(value["old_instances"], value["hosts"])
                if h == HOST
            )
            write(self.path / "stop.json", value)
            (self.path / "retire").touch()
            return self.join()
        if kind == "finish":
            rows = self.collect("rank", 430)
            self.join()
            return rows
        return super().act(kind, value)


class Monitor:
    """Consume all-rank receipts, promoting only a complete replicated index."""

    def __init__(self, m, original, phase="new"):
        self.m = m
        self.p = m.ctx.sop_planner
        self.path = ROOT / phase
        self.cmd = read(self.path / "command.json")
        self.identity = dict(self.p.inbox.binding)
        self.position = 0
        self.times = {}
        self.saved = {}
        self.start = self.last = self.cmd["checkpoint"]
        self.tp = next(len(g) for a, g in self.cmd["groups"] if a == "TP")
        self.dp = next(len(g) for a, g in self.cmd["groups"] if a == "DP")
        index = self.cmd.get("shards") or [r["saved"]["digest"] for r in original[:8]]
        self.commit(self.start, index, initial=True)

    def folder(self, step):
        return self.p.view.checkpoint / f"iter_{step:07d}"

    def stat(self, step):
        out = []
        for i in range(CONFIG["tp"] * CONFIG["pp"]):
            path = self.folder(step) / f"{i}.pt"
            st = path.stat()
            if path.is_symlink() or not path.is_file() or not st.st_size:
                raise ValueError("missing or empty shard")
            out.append((st.st_ino, st.st_size, st.st_mtime_ns))
        return out

    def commit(self, step, index, initial=False):
        self.saved[step] = index, self.stat(step)
        write(
            self.path / f"index-{step}.json",
            dict(step=step, shards=index, identity=self.load(step)[0]),
        )
        if not initial:
            checkpoint_event(self.m, "checkpoint_saved", step)
            trace(
                "checkpoint",
                epoch=self.p.view.epoch,
                step=step,
                identity=self.load(step)[0],
            )
        # Bound temporary storage on the retained host.
        for old in sorted(self.saved)[:-2]:
            del self.saved[old]
            for path in self.folder(old).glob("*.pt"):
                path.unlink()

    def load(self, step):
        index, stat = self.saved[step]
        if self.stat(step) != stat:
            raise ValueError("checkpoint changed")
        identity = digest(
            [self.identity, step, CONFIG["batch"], CONFIG["tp"], CONFIG["pp"], index]
        )
        return identity, step * CONFIG["batch"], tuple(digest([h]) for h in index) * 2

    def retire(self, cmd, stop):
        stopped = stop(cmd)
        # Once fenced, consume the tail that raced with the decision. A newer
        # save cannot retroactively change the approved restore point.
        self.drain(final=True)
        return FencedGroup(stopped, self.last, self.samples, CONFIG["batch"])

    def drain(self, *, final=False):
        path = self.path / "updates.jsonl"
        if not path.exists():
            return
        with path.open() as stream:
            stream.seek(self.position)
            while True:
                line = stream.readline()
                if not line.endswith("\n"):
                    return
                self.position = stream.tell()
                msg = json.loads(line)
                step = msg["step"]
                assert step == self.last + 1
                self.last = step
                rows, times, parts = zip(*msg["members"])
                assert len(rows) == self.p.view.world
                for i, row in enumerate(rows):
                    assert (row["rank"], row["iteration"]) == (i, step)
                    assert row["instance"] == self.p.view.instances[i]["instance"]
                    assert row["attempt"] == self.identity["attempt"]
                    assert row["epoch"] == self.identity["epoch"]
                    assert (
                        not row["skipped"]
                        and row["consumed_samples"] == step * CONFIG["batch"]
                    )
                    if not final and step > self.start + 1:
                        with (
                            self.p.root / "steps" / (row["instance"] + ".jsonl")
                        ).open("a") as out:
                            print(json.dumps(row), file=out)
                self.samples = rows[0]["consumed_samples"]
                self.times[step] = max(times)
                if final:
                    continue
                # The existing per-step timer stops before checkpoint export.
                self.p.inbox.review.observe(
                    dict(
                        cur_iter=step,
                        iter_time_ms=1000 * max(times),
                        consumed_samples=self.samples,
                        skipped_iterations=0,
                    )
                )
                if any(parts):
                    self.commit(
                        step,
                        original_index(
                            parts, CONFIG["tp"], CONFIG["pp"], self.tp, self.dp
                        ),
                    )


def manage(c, call):
    class Agents:
        def probe(self, host, ticket):
            (data,) = call("probe", host)
            return data

    agents = Agents()
    site = site_for(c, agents)
    init = c.ready()
    trace("initial", private=init, map=NAME, config=CONFIG)
    assert init["hosts"] == list(ALL[:2]) and init["spare"] == ALL[2]

    # The original group owns the shrink notice. It needs no new allocation.
    c.bind(ATTEMPT, 0)

    class LocalPort(HostPort):
        def reconcile(self, request, allocation):
            # site.get_job_nodes checks the outer step and the private parent.
            valid, hosts = site.get_job_nodes()
            assert (
                valid and (request.job_id, request.attempt, request.epoch) == self.scope
            )
            assert set(hosts) == set(allocation) == set(HOSTS[:2])
            trace("local", allocation=allocation, outer=site.record)
            return site.record

    local = LocalPort(c)
    m, original, failed, pause, launch_workers, retire = run(call, site, port=local)
    p = m.ctx.sop_planner
    monitor = Monitor(m, original)
    assert failed["host"] == HOSTS[1] and p.view.steps.common == CONFIG["save"] + 1
    assert all(r["host"] == HOSTS[0] for r in original[:8])
    baseline = tuple(max(col) for col in zip(*(r["timings"] for r in original)))[
        4 : CONFIG["save"]
    ]
    reference = 1000 * median(baseline)
    p.inbox.review.reference = reference
    owner = p.inbox.impact_owner
    owner.connect(local)
    layout = ReturnToSize(
        ATTEMPT,
        p.view.epoch,
        tuple((r["host"], r["device"]) for r in original),
        groups(CONFIG["tp"], CONFIG["pp"], 2),
        (failed["host"], failed["device"]),
        CONFIG["batch"],
        CONFIG["sequence"],
        baseline,
        monitor.load,
    )
    trace(
        "shrunk",
        epoch=p.view.epoch,
        first=p.view.steps.common,
        world=p.view.world,
        pause_s=pause,
        baseline=baseline,
        reference_ms=reference,
        report_advance=True,
        window=p.inbox.review.window,
        threshold=p.inbox.review.threshold,
    )
    c.bind(**p.inbox.binding)
    port = StreamPort(c)
    ticket = c.check(ALL[2])
    trace("inspection", node=HOSTS[2], round=ticket)
    full = []

    def launch(cmd):
        assert c.nodes() == list(ALL)
        rows = launch_workers(
            dict(
                cmd,
                phase="full",
                config=CONFIG,
                groups=cmd["partition"]["groups"],
                shards=monitor.saved[cmd["checkpoint"]][0],
            )
        )
        f = publish(ROOT / "expanded", site, rows, cmd["checkpoint"])
        full.append(f)
        return cmd["request"], f.ctx.sop_inbox, {r["rank"]: r["loaded"] for r in rows}

    archive = Path("return-history.json")
    costs = timing(
        CONFIG, HOSTS, ATTEMPT, read(archive) if archive.exists() else [], pause
    )
    trace("handover_cost", **costs)
    profile = dict(bottleneck_host=layout.source, **costs)
    with closing(owner), closing(
        Sharing(p, port, init["job"], profile=profile, budget_ms=110000, dual=True)
    ) as s:
        s.bind_checkpoint(lambda cmd: monitor.retire(cmd, retire), launch)
        s.bind_return(layout, monitor.times)
        s.enable_execution()
        deadline = time.monotonic() + 430
        last = None
        while time.monotonic() < deadline:
            if ticket is not None and port.ready_due():
                inspect_free(c, agents, HOSTS[2], ticket)
                ticket = None
            monitor.drain()
            plan, _ = tick(m)
            report = p.last_benefit or {}
            key = (
                report.get("verdict"),
                report.get("from_step"),
                s.stage,
                bool(s.receiving),
            )
            if key != last:
                trace(
                    "decision",
                    step=p.view.steps.common,
                    plan=plan["action"],
                    reason=plan["reason"],
                    benefit=report,
                    stage=s.stage,
                )
                last = key
            assert not s.hold, s.hold
            if s.proof:
                write(ROOT / "return-proof.json", s.proof)
                trace("expanded", proof=s.proof)
                call("resume", None)
                inspect_free(c, agents, layout.source)
                assert set(c.nodes()) == {ALL[0], ALL[2]}
                break
            if port.returned:
                inspect_free(c, agents, HOSTS[2])
                assert c.nodes() == list(ALL[:2])
                port.returned = False
            if p.view.steps.common == CONFIG["end"] and not s.receiving and not s.move:
                if ticket is not None:
                    inspect_free(c, agents, HOSTS[2], ticket)
                break
            time.sleep(0.04)
        else:
            raise TimeoutError("no completion")
        if full:
            # The normal inbox bounds the records read per tick. Consume them
            # during training, including after an expansion to the full layout.
            m = full[0]
            p = m.ctx.sop_planner
            p.inbox.review.reference = reference
            active = Monitor(m, original, "full")
            while p.view.steps.common < CONFIG["end"]:
                if time.monotonic() > deadline:
                    raise TimeoutError("expanded group stopped progressing")
                active.drain()
                tick(m)
                assert not p.view.steps.issue
                time.sleep(0.05)
        final = call("finish", None)
        steps = p.view.steps
        assert (
            len(final) == p.view.world
            and not steps.issue
            and steps.common == steps.updated == CONFIG["end"]
        )
        assert steps.samples == CONFIG["batch"] * CONFIG["end"]
        trace(
            "complete",
            epoch=p.view.epoch,
            world=p.view.world,
            common=steps.common,
            samples=steps.samples,
            nodes=c.nodes(),
        )


def main():
    logging.disable(logging.INFO)
    CONFIG.update(
        online=True,
        save=24,
        fault=26,
        end=int(os.environ["GROW_END"]),
        width=int(os.environ["GROW_WIDTH"]),
        sequence=int(os.environ["GROW_SEQ"]),
        interval=int(os.environ["GROW_SAVE"]),
        straggler_ms=int(os.environ.get("GROW_STRAGGLER_MS", "0")),
    )
    assert CONFIG["end"] > CONFIG["fault"] and CONFIG["interval"] > 0
    supervisor = Agent()
    count = 0

    def call(kind, value):
        nonlocal count
        count += 1
        write(SHARED / f"cmd.{count}", dict(kind=kind, value=value))
        rows = supervisor.act(kind, value)
        for index in (1, 2):
            rows += wait(
                SHARED / f"ack.{index}.{count}", 455 if kind == "finish" else 165
            )
        return rows

    try:
        if INDEX:
            for i in range(1, 41):
                msg = wait(SHARED / f"cmd.{i}", 560)
                if msg["kind"] == "close":
                    return
                out = supervisor.act(msg["kind"], msg["value"])
                write(SHARED / f"ack.{INDEX}.{i}", out)
        else:
            c = Client(LOCAL)
            try:
                manage(c, call)
            finally:
                write(SHARED / f"cmd.{count+1}", dict(kind="close"))
                if (LOCAL / "ready.json").exists():
                    c.close()
    finally:
        supervisor.close()


if __name__ == "__main__":
    main()
