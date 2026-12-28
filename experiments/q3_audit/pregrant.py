"""Offline Q2 baseline before any spare is delivered. No scheduler calls."""

from collections import Counter
import csv
import io
import logging
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from tools import replay_cm as r


def replay(d, root):
    # Feed only H1 plus the process exit and the verified pre-failure DP state.
    (alarm,) = [v for v in r.lines(d / "watch/watch.jsonl") if v["kind"] == "H1"]
    b, exit_record = r.restore_dp(d, root, [alarm])
    # Controlled inventory: these experiments separately removed the failed
    # rank's host. Model that allocation change and positive survivor checks.
    lost = b["hosts"][exit_record["rank"]]
    kept = [h for h in b["hosts"] if h != lost]
    m = r.manager(root, r.Site(b["hosts"], kept, passed=kept))
    plan, _ = r.tick(m)
    req = m.ctx.sop_planner.dp.request
    assert plan["reason"] == "no_authorized_spare" and plan["action"] == "WAIT"
    assert plan["missing_nodes"] == req["target"] == 1
    assert req["minimum"] == int(not plan["single_dp_shrink_feasible"])
    # Only now consult the old request and the recorded node snapshots.
    events = r.lines(d / "decisions.jsonl")
    (recorded,) = [e for e in events if e["event"] == "requested"]
    assert any(e.get("raw") == alarm for e in events[: events.index(recorded)])
    assert (req["minimum"], req["target"]) == (recorded["minimum"], recorded["target"])
    snapshots = [
        e for e in r.lines(d.parent / "events.jsonl") if e["kind"] == "snapshot"
    ]
    assert snapshots[0]["nodes"][lost][0] == "ALLOCATED"
    assert snapshots[-1]["nodes"][lost][0] == "DOWN"
    return dict(
        path=d.relative_to(r.OUTPUT).as_posix(),
        action=plan["action"],
        missing_nodes=plan["missing_nodes"],
        shrink_feasible=int(plan["single_dp_shrink_feasible"]),
        dp_minimum=req["minimum"],
        archived_minimum=recorded["minimum"],
        target=req["target"],
        plan_from_step=plan["from_step"],
        dp_committed=b["committed"],
    )


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    logging.disable(logging.WARNING)
    rows = []
    for group, expected in (
        ("Duel", 14),
        ("Async", 19),
        ("Goodput", 18),
        ("Reserve", 32),
    ):
        src = r.OUTPUT / f"CCLD-{group}" / "evidence"
        files = sorted(src.rglob("state.json"))
        assert len(files) == expected, group
        for f in files:
            with TemporaryDirectory() as tmp:
                rows.append(replay(f.parent, Path(tmp)))
        print(group, dict(Counter(x["dp_minimum"] for x in rows[-expected:])))
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    target = r.ROOT / "results/q3-pregrant.csv"
    if "--write" in sys.argv:
        target.write_text(out.getvalue())
    assert target.read_text() == out.getvalue()
    print("pregrant", len(rows), dict(Counter(x["dp_minimum"] for x in rows)))


if __name__ == "__main__":
    main()
