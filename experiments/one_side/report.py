"""Re-audit complete pairs in chronological order. Only count each auto decision once."""

from pathlib import Path
import csv, json, sys
from statistics import median

if __package__:
    from .verify import audit, load
else:
    from verify import audit, load


def crossover(rate, post, delay):
    if rate < post:
        return delay / (1 - rate / post) / 60
    return None


def results(folders):
    history = []
    for folder in folders:
        d = Path(folder)
        row = audit(d)
        extra = row["total"] - 89
        auto = bool(row["selected"])
        run = "auto1" if auto else "stay1"
        sealed = load(d / "result/node-0" / run / "sealed.json")
        choices = sealed["offer"]["history"]
        if "pause_s" in sealed["offer"]:
            # The first four archived pairs predate per-launch timing.
            assert choices == [
                {k: v for k, v in entry.items() if k != "restart_init_s"}
                for entry in history
            ]
        else:
            assert choices == history
        assert sealed["offer"]["ready_in_s"] == 0
        assert sealed["offer"]["candidate"] == row["restored"][1]
        if auto and "pause_s" in sealed["offer"]:
            assert choices and sealed["offer"]["pause_s"] == median(
                h["pause_s"] for h in choices
            )
        pred = next(x for x in row["predictions"] if x["phase"] == run)
        observed = row["replacement_steady_tps"]
        stay = row["stay_steady_tps"]
        planned = pred["estimate_tps"]
        pause = row["history"]["pause_s"]
        tagged = sealed["benefit"]
        if auto:
            assert tagged["forecast"]["observations"] == len(choices)
            assert tagged["forecast"]["typical"] == planned
        gap = row["actual_gain_s"]
        moved = pred["decision"] == "REPLACE"
        s = {
            line.split("Scenario ")[1].split(",")[0]
            for line in (d / "job.log").read_text().splitlines()
            if "Scenario " in line
        }
        (scenario,) = s
        traffic = [
            sum(v[j] for k, v in pred["traffic"].items() if int(k.split("-")[0]) >= 8)
            for j in range(4)
        ]
        assert sum(traffic) > 0 and not traffic[0]
        measured = dict(
            run=d.name,
            scenario=scenario,
            step=row["step"],
            remaining_steps=extra,
            prior_pairs=len(choices),
            action=pred["decision"] if auto else "calibration",
            reason=pred["reason"] if auto else None,
            before_tps=pred["before_tps"],
            current_tps=pred["current_tps"],
            predicted_tps=planned,
            measured_stay_tps=stay,
            measured_swap_tps=observed,
            relative_error_pct=pred["actual_error_pct"],
            predicted_uplift_pct=(
                (planned / pred["current_tps"] - 1) * 100 if auto else None
            ),
            measured_uplift_pct=(observed / stay - 1) * 100,
            predicted_pause_s=tagged["pause_s"] if auto else None,
            measured_pause_s=pause,
            to_layout_s=row["to_layout_s"],
            layout_to_loaded_s=row["layout_to_loaded_s"],
            loaded_to_update_s=row["loaded_to_update_s"],
            first_update_s=row["first_update_s"],
            predicted_stay_s=sealed["projected"]["continue_s"] if auto else None,
            predicted_swap_s=sealed["projected"]["move_s"] if auto else None,
            measured_stay_s=row["stay_s"],
            measured_swap_s=row["switch_s"],
            predicted_gain_s=pred["expected_gain_s"],
            measured_gain_s=gap,
            signed_error_s=pred["error_s"],
            regret_s=(max(0, -gap) if moved else max(0, gap)) if auto else None,
            projected_break_even_min=(
                crossover(pred["current_tps"], planned, tagged["pause_s"])
                if auto
                else None
            ),
            retrospective_break_even_min=crossover(stay, observed, pause),
            **{
                f"rail_{i}_share_pct": 100 * n / sum(traffic)
                for i, n in enumerate(traffic)
            },
        )
        yield {
            k: round(v, 6) if isinstance(v, float) else v for k, v in measured.items()
        }
        # Freeze the baseline across both trials of the stress condition.
        if not scenario.endswith("slow"):
            history.append(row["history"])


if __name__ == "__main__":
    data = list(results(sys.argv[1:]))
    out = csv.DictWriter(sys.stdout, fieldnames=data[0], lineterminator="\n")
    out.writeheader()
    out.writerows(data)
