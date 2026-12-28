"""Supplementary observed prefixes of the long jobs, with no fitted time model."""

from pathlib import Path
import argparse, csv, json, sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.hybrid_grant.score import forecast, native
from experiments.hybrid_grant.paired import metrics
from experiments.one_side.verify import lines, load, one, updates


def clock(d, move):
    p = d / "result/node-0"
    src = lines(p / "auto1/worker-0.jsonl")
    step = updates(lines(p / "resume1/worker-0.jsonl") if move else src)
    branch = one(src, "branch")["mono"]
    saved = updates(src)[89]["mono"]
    assert saved < branch < step[90]["mono"]
    return [(step[i]["mono"] - branch) / 1e9 for i in range(90, 890)], (
        branch - saved
    ) / 1e9


def curve(stay, move):
    pair = metrics(stay, move, 889)
    assert pair["checkpoint_matches"] and pair["final_matches"]
    keep, a = clock(stay, False)
    swap, b = clock(move, True)
    p = move / "result/node-0"
    price = load(p / "auto1/sealed.json")
    cm = forecast(price["benefit"], price["profile"]["history"])
    ctld = native(p, lines(p / "chain.jsonl"), price)
    branch = [x - y for x, y in zip(keep, swap)]
    full = [x + a - b for x in branch]

    def crossing(x):
        # Require the move to remain ahead until the last measured update.
        last = max((i + 1 for i, val in enumerate(x) if val <= 0), default=0)
        return last + 1 if last < len(x) else None

    return (
        dict(
            attempts=pair["attempts"],
            matched=pair["final_matches"],
            branch_to_common_s=pair["branch_to_common_s"],
            stay_s=pair["stay_s"],
            move_s=pair["move_s"],
            saved_s=pair["saved_s"],
            saved_from_update89_s=pair["saved_from_update89_s"],
            cm_saved_s=cm["cm_saved_s"],
            meta_saved_s=ctld["meta_saved_s"],
            break_even=crossing(branch),
            break_even_with_gate=crossing(full),
            selected={str(k): branch[k - 1] for k in (256, 448, 576, 800)},
        ),
        branch,
        full,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    cfg = load(opts.folder / "manifest.json")
    stay = opts.folder / next(x["stay"] for x in cfg["pairs"] if x["steps"] == 800)
    summary = []
    data = {"steps": list(range(1, 801))}
    for run in cfg["sensitivity"]:
        row, branch, full = curve(stay, opts.folder / run)
        summary.append(row)
        attempt = row["attempts"]["move"]
        data["branch_" + attempt] = branch
        data["with_gate_" + attempt] = full
        print(
            attempt,
            round(row["saved_s"], 3),
            row["break_even"],
            row["break_even_with_gate"],
        )
    opts.output.mkdir(parents=True, exist_ok=True)
    (opts.output / "sensitivity.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    with (opts.output / "prefixes.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(data)
        writer.writerows(zip(*data.values(), strict=True))


if __name__ == "__main__":
    main()
