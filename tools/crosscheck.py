"""Vary only the inventory of one archived Megatron interruption."""

import csv, io, logging, sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from tools import replay_cm as r


def run():
    original = r.Site
    rows = []
    for desc, passed, failed, give in [
        ("pass", "original", "", False),
        ("unknown", "", "", True),
        ("fail_no_spare", "", "original", False),
        ("fail_plus_passed_spare", "new", "original", True),
        ("fail_plus_failed_spare", "", "both", True),
    ]:

        def inventory(active, assigned, seen):
            assert len(active) == 1
            granted = assigned + (["spare-X"] if give else [])
            return original(
                active,
                granted,
                active if passed == "original" else (["spare-X"] if passed else []),
                granted if failed == "both" else (active if failed else []),
            )

        with TemporaryDirectory() as t, patch.object(r, "Site", inventory):
            plan, _ = r.mixed(r.OUTPUT / "CCLD-Q1/evidence/result/interrupted", Path(t))
        rows.append(
            dict(
                assumed_check=desc,
                command=plan["action"],
                reason=plan["reason"],
                step=plan["from_step"],
                new_hosts=",".join(sorted(set(plan["target"]) - set(plan["original"]))),
            )
        )
    assert [row["command"] for row in rows] == [
        "RESTART_SAME",
        "WAIT",
        "WAIT",
        "REPLACE",
        "WAIT",
    ], rows
    return rows


def legacy():
    # Run the original single-DP route under the patched CM, without Q2 mode.
    sys.path.append(str(r.RUNTIME))
    import replay
    from collections import Counter

    paths = sorted((r.OUTPUT / "CCLD-Reserve/evidence").glob("*/*/[ac]/state.json"))
    paths += sorted((r.OUTPUT / "CCLD-Duel/evidence").glob("*/[ab]/state.json"))
    cases = [replay.run_case(p.parent) for p in paths]
    assert len(cases) == 46 and all(c["verified"] for c in cases)
    counts = Counter(c["mode"] for c in cases)
    assert counts == {"replace": 38, "shrink": 8}
    print("Existing single-DP path", dict(counts))


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("assertions required")
    logging.disable(logging.WARNING)
    rows = run()
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    p = r.ROOT / "results/placement.csv"
    if "--check" in sys.argv:
        assert stream.getvalue() == p.read_text()
    else:
        p.write_text(stream.getvalue())
    print(stream.getvalue())
    legacy()
