"""Offline counterexample. Model observer silence, never signal a live process."""

import argparse
import json
import logging, time
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import replay_cm as cm
from adapters.cm import TRAIN_NO_UPDATE_THRESHOLD, INTERVAL_MONITOR


def scenario(source, mode):
    with TemporaryDirectory() as td:
        d = Path(td)
        # Only supervisor and framework channels. Keep real worker progress as ground truth.
        active = cm.restore_inputs(source, d)
        meta = cm.read(d / "manifest.json")
        ck = d / "checkpoint"
        meta["checkpoint"] = str(ck)
        cm.put(d / "manifest.json", meta)
        version = ck / "iter_0000089"
        version.mkdir(parents=True)
        for i in range(8):
            (version / f"{i}.pt").write_bytes(b"listing only")
        last = []
        withheld = []
        for f in (d / "steps").glob("*.jsonl"):
            rows = cm.lines(f)
            assert rows[88]["iteration"] == 89
            last.append(rows[-1]["iteration"])
            withheld.append((f, rows[89]))
            f.write_text("".join(json.dumps(x) + "\n" for x in rows[:89]))
        assert len(last) == 16 and min(last) > 89
        m = cm.manager(d, cm.Site(active, active, active))

        def send(t, **evt):
            m.event_bus.publish(cm.Event(t, {**m.ctx.sop_inbox.binding, **evt}))

        send(
            cm.EventType.LOG_MONITOR,
            type="checkpoint_saved",
            iteration=89,
            path=str(ck),
        )
        assert cm.tick(m)[0]["action"] == "CONTINUE"
        send(cm.EventType.LOG_MONITOR, type="hang", cur_iter=89)
        assert cm.tick(m)[0]["action"] == "WAIT"
        if mode == "explicit_gap":
            send(cm.EventType.RECOVERY_EVIDENCE, kind="input_gap")
        if mode == "delivered":
            for f, row in withheld:
                cm.append(f, row)
        # Advance the no-progress clock in the replay only.
        m.ctx.sop_planner.progress_at -= float(TRAIN_NO_UPDATE_THRESHOLD) + 1
        if mode in ("confirmed", "stale", "one_missing", "ahead", "recovered", "exit"):
            for rank, proc in m.ctx.sop_inbox.view.instances.items():
                if mode in ("one_missing", "exit") and rank == 8:
                    continue
                failed = mode == "recovered" and rank == 8
                send(
                    cm.EventType.RECOVERY_EVIDENCE,
                    kind="input_gap" if failed else "step_observation",
                    rank=rank,
                    **proc,
                    source="steps",
                    observed_ns=time.time_ns()
                    - (
                        int(3 * float(INTERVAL_MONITOR) * 1e9) if mode == "stale" else 0
                    ),
                    iteration=90 if mode == "ahead" and rank == 8 else 89,
                )
        if mode == "exit":
            send(
                cm.EventType.RECOVERY_EVIDENCE,
                kind="process_exit",
                rank=8,
                **m.ctx.sop_inbox.view.instances[8],
                code=1,
            )
        p = cm.tick(m)[0]
        prior_action = p["action"]
        if mode == "recovered":
            assert prior_action == "WAIT"
            for f, row in withheld:
                cm.append(f, row)
            for rank, proc in m.ctx.sop_inbox.view.instances.items():
                send(
                    cm.EventType.RECOVERY_EVIDENCE,
                    kind="step_observation",
                    source="steps",
                    rank=rank,
                    **proc,
                    observed_ns=time.time_ns(),
                    iteration=90,
                )
            p = cm.tick(m)[0]
        info = m.ctx.sop_planner.last_coverage
        assert p["action"] == EXPECTED[mode]
        return dict(
            mode=mode,
            archived_final_step=(
                min(last) if mode not in ("confirmed", "exit") else None
            ),
            prior_action=prior_action,
            missing_or_stale=info["missing_or_stale"],
            watermark_mismatch=info["watermark_mismatch"],
            writer_failed=info["writer_failed"],
            common_step=m.ctx.sop_planner.updated,
            threshold_s=float(TRAIN_NO_UPDATE_THRESHOLD),
            action=p["action"],
            reason=p["reason"],
        )


EXPECTED = dict(
    delivered="CONTINUE",
    silent="WAIT",
    explicit_gap="WAIT",
    one_missing="WAIT",
    stale="WAIT",
    ahead="WAIT",
    recovered="CONTINUE",
    confirmed="RESTART_SAME",
    exit="RESTART_SAME",
)


if __name__ == "__main__":
    logging.disable(logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = [scenario(args.source, mode) for mode in EXPECTED]
    if args.check:
        assert rows == cm.read(cm.ROOT / "results" / "step-coverage.json")
        print("step-coverage.json", len(rows))
    else:
        print(json.dumps(rows, indent=2))
