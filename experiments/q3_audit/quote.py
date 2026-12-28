"""Vary only the resource response to a fixed Megatron prefix at update 89."""

import csv
import io
import logging
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from tools.replay_handover import (
    BASE,
    BoundaryHealth,
    audit,
    ingest,
    inspect,
    r,
    record_checkpoint,
    start,
)


def cases(run, updates, history):
    src = BASE / run / "result/node-0/auto1"
    req = r.read(src / "switch-offer.json")
    # As in the Q2 replay, calibrate only on the two earlier completed moves.
    assert [x["attempt"] for x in req["history"]] == [x["attempt"] for x in history]
    req.pop("pause_s", None)
    req["history"] = history
    for wait, grant in ((None, False), (40, False), (10, False), (0, False), (0, True)):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            m = start(src, root, scenario=True)
            m.ctx.sop_inbox._transport_health = BoundaryHealth()
            site = m.slurm_mgr
            site.assigned = site.active + ([req["candidate"]] if grant else [])
            site.passed = set(site.assigned)
            m.log_monitor.train_samples = (89 + updates) * 4
            ingest(m, src, -1, 89)
            record_checkpoint(m, 89)
            if wait is not None:
                r.put(root / "switch-offer.json", dict(req, ready_in_s=wait))
            plan, result = inspect(m)
            assert result["remaining_tokens"] == updates * 512
            assert plan["action"] == (
                "REPLACE" if grant and run == "c2" else "CONTINUE"
            )
            assert plan["missing_nodes"] == 0
            yield dict(
                run=run,
                quote_s=wait,
                assigned=int(grant),
                action=plan["action"],
                missing_nodes=plan["missing_nodes"],
                verdict=result["verdict"],
                saved_s=result.get("saved_s"),
                conservative_s=result.get("conservative_saved_s"),
            )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    logging.disable(logging.WARNING)
    history = [audit(BASE / run)["history"] for run in ("a4", "b1")]
    rows = [*cases("c2", 800, history), *cases("d1", 1280, history)]
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
        )
    target = r.ROOT / "results/q3-quote.csv"
    if "--write" in sys.argv:
        target.write_text(out.getvalue())
    assert target.read_text() == out.getvalue()
    print(out.getvalue(), end="")
