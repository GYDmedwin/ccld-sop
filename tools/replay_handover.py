"""Replay each pre-decision prefix with the historical grant and a matched timing model."""

import argparse
import csv
import io
import logging
from tempfile import TemporaryDirectory
from tools.replay_benefit import r, start, ingest, record_checkpoint, inspect
from experiments.one_side.boundary import BoundaryHealth
from experiments.one_side.verify import audit
from experiments.one_side.report import results

BASE = r.OUTPUT / "CCLD-Switch" / "evidence"
OUT = r.ROOT / "results" / "handover.csv"


def evaluate(src, root, count, history, visible):
    req = r.read(src / "switch-offer.json")
    req.pop("pause_s")
    # Reconstruct only arms that had actually completed at prediction time.
    assert req["history"] == [
        {k: v for k, v in row.items() if k != "restart_init_s"} for row in history
    ]
    req["history"] = list(history)
    m = start(src, root, scenario=True)
    site = m.slurm_mgr
    site.assigned = site.active + [req["candidate"]]
    site.passed = set(site.assigned)
    if not visible:
        site.get_job_nodes = lambda **kwargs: (False, [])
    m.ctx.sop_inbox._transport_health = BoundaryHealth()
    m.log_monitor.train_samples = (89 + count) * 4
    ingest(m, src, -1, 89)
    record_checkpoint(m, 89)
    r.put(root / "switch-offer.json", req)
    plan, b = inspect(m)
    assert b["remaining_tokens"] == count * 512
    return plan["action"], b


def replay():
    history = []
    # The two stress trials shared a frozen calibration set. The first could
    # not see its grant. Do not retroactively correct that observation.
    for run, n, visible in (
        ("a4", 256, True),
        ("b1", 1536, True),
        ("c1", 800, False),
        ("c2", 800, True),
    ):
        d = BASE / run
        src = d / "result/node-0" / ("stay1" if run == "a4" else "auto1")
        with TemporaryDirectory() as td:
            action, b = evaluate(src, r.Path(td), n, history, visible)
        # Only after generating the plan, open the two outcomes for scoring.
        x = audit(d)
        if history:
            baseline = r.read(src / "sealed.json")
            assert b["forecast"] == baseline["benefit"]["forecast"]
            cost = x["history"]["pause_s"]
            new = b["pause_s"]
            old = baseline["benefit"]["pause_s"]
            gain = x["actual_gain_s"]
            assert (
                abs(b["saved_s"] - (baseline["projected"]["saved_s"] + old - new))
                < 1e-6
            )
            yield dict(
                run=run,
                history=len(history),
                init_s=b["init_s"],
                old_pause_s=old,
                new_pause_s=new,
                slow_pause_s=b["handover"]["slow"],
                actual_pause_s=cost,
                old_abs_error_s=abs(old - cost),
                new_abs_error_s=abs(new - cost),
                old_gain_s=baseline["projected"]["saved_s"],
                new_gain_s=b["saved_s"],
                conservative_gain_s=b["conservative_saved_s"],
                actual_gain_s=gain,
                action=action,
                verdict=b["verdict"],
                regret_s=max(0, -gain if action == "REPLACE" else gain),
            )
        else:
            assert b["verdict"] == "no_handover_history" and action == "CONTINUE"
        if run in ("a4", "b1"):
            history.append(x["history"])


if __name__ == "__main__":
    logging.disable(logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = list(replay())
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k: round(v, 6) if type(v) is float else v for k, v in row.items()})
    if args.check:
        assert OUT.read_text() == out.getvalue()
        # Hold out the subsequent physical run from all fitting and replay metrics.
        for phase in ("auto1", "stop2"):
            folder = BASE / "d1" / "result/node-0" / phase
            sealed = r.read(folder / "sealed.json")
            assert (
                sealed["observation"]["reported_ranks"] == 16
                and sealed["observation"]["valid"]
            )
            for f in (folder / "events").glob("*.jsonl"):
                proc = r.lines(f)[0]
                rows = r.lines(folder / "observations" / f.name)
                assert any(row["observed_ns"] <= sealed["wall_ns"] for row in rows)
                assert all(
                    row["kind"] == "step_observation"
                    and all(
                        row[k] == proc[k]
                        for k in ("attempt", "epoch", "instance", "rank", "pid")
                    )
                    for row in rows
                )
        audited = list(results([BASE / n for n in ("a4", "b1", "c1", "c2", "d1")]))
        for filename, data in [
            ("one-side.csv", audited[:-1]),
            ("handover-live.csv", audited[-1:]),
        ]:
            dest = io.StringIO()
            writer = csv.DictWriter(dest, fieldnames=data[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
            assert (OUT.parent / filename).read_text() == dest.getvalue()
    else:
        OUT.write_text(out.getvalue())
    print(out.getvalue(), end="")
