"""Run the live CM adapter against archived evidence with no Slurm access."""

import csv
import logging
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from experiments.q3_audit.quote import (
    BASE,
    BoundaryHealth,
    audit,
    ingest,
    inspect,
    r,
    record_checkpoint,
    start,
)
from adapters.coordination import Coordination
from ccld_sop.capacity import Quote


def pregrant(folder, root, minimum):
    (alarm,) = [v for v in r.lines(folder / "watch/watch.jsonl") if v["kind"] == "H1"]
    b, lost = r.restore_dp(folder, root, [alarm])
    hosts = b["hosts"]
    kept = [h for i, h in enumerate(hosts) if i != lost["rank"]]
    m = r.manager(root, r.Site(hosts, kept, passed=kept))
    port = Mock()
    port.readback.return_value = None
    p = m.ctx.sop_planner
    session = Coordination(p, port, b["job"], budget_ms=30000)
    try:
        plan, _ = r.tick(m)
        assert plan["reason"] == ("no_authorized_spare" if minimum else "survivors_fit")
        assert p.dp.request["minimum"] == minimum
        p.evaluate()
        assert not port.quote.called and port.submit.call_count == minimum
        if minimum:
            req, budget = port.submit.call_args.args
            assert budget == 30000 and req.minimum == req.target == 1
            assert req.request_id == p.dp.request["request"]
            assert req.update == b["committed"] and req.retained == tuple(kept)
    finally:
        session.close()


def estimate(run, updates, history, eta, grant, root, baseline):
    src = BASE / run / "result/node-0/auto1"
    prior = r.read(src / "switch-offer.json")
    prior.pop("pause_s", None)
    m = start(src, root, scenario=True)
    m.ctx.sop_inbox._transport_health = BoundaryHealth()
    site = m.slurm_mgr
    site.assigned = site.active + ([prior["candidate"]] if grant else [])
    site.passed = set(site.assigned)
    m.log_monitor.train_samples = (89 + updates) * 4
    ingest(m, src, -1, 89)
    record_checkpoint(m, 89)
    port = Mock()
    port.quote.side_effect = lambda req: Quote(req, prior["candidate"], eta)
    if grant:
        r.put(root / "switch-offer.json", dict(prior, history=history, ready_in_s=0))
    p = m.ctx.sop_planner
    session = Coordination(
        p,
        port,
        m.job_name,
        budget_ms=30000,
        profile=dict(history=history, profile=prior["profile"]),
    )
    try:
        plan, result = inspect(m)
        if not grant:
            assert plan["action"] == "CONTINUE"
            session.pending[1].result(timeout=2)
            plan, result = inspect(m)
        assert not port.submit.called and port.quote.call_count == int(not grant)
        assert plan["action"] == ("REPLACE" if grant and run == "c2" else "CONTINUE")
        expected = next(
            x
            for x in baseline
            if x["run"] == run
            and x["quote_s"] == str(eta)
            and x["assigned"] == str(int(grant))
        )
        assert plan["action"] == expected["action"]
        assert result["verdict"] == (
            "optional_gain"
            if expected["verdict"]
            in ("no_usable_grant", "await_capacity_while_training")
            else expected["verdict"]
        )
        saved = result["conservative_saved_s"]
        assert (saved is None and not expected["conservative_s"]) or round(
            saved, 6
        ) == float(expected["conservative_s"])
        print(
            run,
            eta,
            "owned" if grant else "quote",
            plan["action"],
            result["verdict"],
            round(saved, 2) if saved is not None else None,
        )
    finally:
        session.close()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    logging.disable(logging.WARNING)
    count = Counter()
    with (r.ROOT / "results/q3-pregrant.csv").open() as f:
        for row in csv.DictReader(f):
            minimum = int(row["archived_minimum"])
            with TemporaryDirectory() as tmp:
                pregrant(r.OUTPUT / row["path"], Path(tmp), minimum)
            count[minimum] += 1
    assert count == {0: 33, 1: 50}
    print("Requests by minimum", count)
    with (r.ROOT / "results/q3-quote.csv").open() as f:
        baseline = list(csv.DictReader(f))
    history = [audit(BASE / run)["history"] for run in ("a4", "b1")]
    for run, n in (("c2", 800), ("d1", 1280)):
        for eta, grant in ((40, False), (10, False), (0, False), (0, True)):
            with TemporaryDirectory() as tmp:
                estimate(run, n, history, eta, grant, Path(tmp), baseline)
