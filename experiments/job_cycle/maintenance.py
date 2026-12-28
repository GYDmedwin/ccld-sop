"""A read-only site check over two live planners with generated step receipts."""

import argparse
from contextlib import ExitStack, closing
import json
import logging
from pathlib import Path
from types import SimpleNamespace

from tools import replay_cm as r
from adapters.coordination import Coordination
from adapters.inspection import JobCheck
from adapters.metastack.operations import SiteReview


class Job:
    def __init__(self, root, number, nodes, stack):
        self.root = root / number
        self.root.mkdir()
        self.scope = (number, "training-" + number, 0)
        self.hosts = nodes[:2]
        meta = dict(
            job=number,
            attempt=self.scope[1],
            epoch=0,
            step_receipts=True,
            checkpoint=str(self.root / "checkpoints"),
        )
        r.create_inbox(
            self.root, meta, dict(world_size=2, groups=[dict(axis="DP", ranks=[0, 1])])
        )
        self.site = r.Site(self.hosts, nodes, nodes)
        self.site.current_job_id = number
        self.m = r.manager(self.root, self.site)
        self.p = self.m.ctx.sop_planner
        self.p.site_check = JobCheck(self.root)
        self.s = stack.enter_context(
            closing(
                Coordination(
                    self.p, SimpleNamespace(scope=self.scope), number, budget_ms=200
                )
            )
        )
        for i in range(2):
            r.append(
                self.root / f"events/{i}.jsonl", self.record(i, kind="process_start")
            )
        self.step(1)

    def record(self, i, **attrs):
        return dict(
            **self.p.inbox.binding,
            job=self.scope[0],
            rank=i,
            pid=int(self.scope[0]) * 100 + i,
            instance=f"worker-{i}",
            host=self.hosts[i],
            device="0",
            **attrs,
        )

    def step(self, n):
        for i in range(2):
            r.append(
                self.root / f"steps/worker-{i}.jsonl",
                self.record(
                    i,
                    kind="step_end",
                    iteration=n,
                    consumed_samples=n * 8,
                    skipped=False,
                ),
            )
        return r.tick(self.m)[0]

    def read(self):
        return self.scope, list(self.site.assigned)


def run(root):
    root.mkdir(parents=True)
    with ExitStack() as stack:
        a = Job(root, "1", ["v0001", "v0002", "v0003"], stack)
        b = Job(root, "2", ["v0004", "v0005"], stack)
        jobs = {"1": a, "2": b}
        check = SiteReview("scheduled-inspection")

        def lookup(number):
            return jobs[number].read()

        def sample(event):
            row = {key[0]: check.status(key, lookup) for key in check.targets}
            r.append(
                root / "review.jsonl",
                dict(event=event, revision=check.revision, jobs=row),
            )
            return row

        targets = {a.scope: (a.root, "v0003"), b.scope: (b.root, "v0004")}
        check.revise(1, targets)
        r.tick(a.m)
        assert sample("only_a_replied")["1"]["progress"] == "unconfirmed"
        a.step(2)
        rows = sample("fresh_progress_a")
        assert rows["1"] == dict(
            allocation="held", use="standby", progress="advanced", common=2
        )
        assert rows["2"] == dict(
            allocation="held", use="unknown", progress="unconfirmed"
        )
        r.tick(b.m)
        b.step(2)
        assert sample("both_replied")["2"]["use"] == "training"
        before = r.read(a.root / "answer.json")
        for i in range(3, 12):
            a.step(i)
        assert r.read(a.root / "answer.json") == before
        check.revise(2, {a.scope: targets[a.scope]})
        r.tick(b.m)
        assert r.read(b.root / "question.json")["host"] is None
        assert not b.p.site_check.current.host
        assert sample("old_answer_ignored") == {
            "1": dict(allocation="held", use="unknown", progress="unconfirmed")
        }
        r.tick(a.m)
        a.step(12)
        assert sample("new_answer")["1"]["allocation"] == "held"
        # An independent allocation record changes. No release was inferred
        # from either job's answer. A missing job binding stays unknown.
        a.site.assigned.remove("v0003")
        assert sample("no_longer_assigned")["1"]["allocation"] == "outside_job"
        assert check.status(a.scope, lambda _: (None, []))["allocation"] == "unknown"
        for job in (a, b):
            assert (
                not job.p.reports.last and not job.p.assistance.last and not job.s.need
            )
            assert job.p.previous["action"] == "CONTINUE"
        return r.lines(root / "review.jsonl")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    logging.disable(logging.INFO)
    print(json.dumps(run(cli.parse_args().folder.resolve())))
