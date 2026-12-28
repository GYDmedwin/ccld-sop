"""Walk-forward test of the compiled MetaStack estimator, with and without lending."""

from collections import Counter
from pathlib import Path
from statistics import mean
import argparse, csv, io, json, subprocess, tempfile
from tools.controller_fixture import compile_controller, ROOT
from adapters.metastack.pressure import report
from experiments.q34.trace import DAY, END, SPLIT, GOAL, HORIZON, spans, timeline, old


def quantile(bins, goal=GOAL):
    """Independent order statistic to check the C controller's cumulative sum."""
    values = [i for i, n in enumerate(bins, 1) for _ in range(n)]
    if not values:
        return 128
    return values[(len(values) * goal - 1) // 10000]


def forecast(exe, history, goal=GOAL):
    stream = "".join(report(d, bins, goal) + "\n" for d, bins, _, _ in history)
    lines = subprocess.check_output(
        [str(exe), "history"], text=True, input=stream
    ).splitlines()
    targets = {}
    for (day, bins, _, events), line in zip(history, lines, strict=True):
        stamp, n, k = map(int, line.split())
        assert stamp == day and n == sum(bins) and quantile(bins, goal) == k
        targets[day] = k
    return targets


def service(periods, limit, targets, duration=1):
    """Retain actual occupied units. One non-preemptible borrower per free unit.
    Re-plan at each day boundary. Matches queue use of idle READY, not total stock.
    Unserved requests fall back externally and still enter the forecast data.
    """
    busy = []
    loans = []
    result = []
    starts = iter(periods)
    pending = next(starts, None)
    for d in range(END):
        t = d * DAY
        busy = [b for b in busy if b > t]
        loans = [due for due in loans if due > d]
        if d >= SPLIT:
            k = targets[d] if isinstance(targets, dict) else targets
            available = limit - len(busy) - len(loans)
            issue = max(0, available - k)
            loans.extend([d + duration] * issue)
            result.append(
                dict(
                    day=d,
                    k=k,
                    ready=available - issue,
                    granted=issue,
                    on_loan=len(loans),
                    owed=max(0, k - available),
                    active=len(busy),
                    arrivals=0,
                    hits=0,
                )
            )
        while pending and pending[0] < t + DAY:
            a, b = pending
            busy = [end for end in busy if end > a]
            ok = len(busy) + len(loans) < limit
            if ok:
                busy.append(b)
            if d >= SPLIT:
                result[-1]["arrivals"] += 1
                result[-1]["hits"] += int(ok)
            pending = next(starts, None)
    assert not pending
    assert all(x["ready"] + x["on_loan"] + x["active"] == limit for x in result)
    return result


def stats(rows):
    hits = sum(x["hits"] for x in rows)
    n = sum(x["arrivals"] for x in rows)
    assert n == 158
    return dict(
        requests=n,
        hits=hits,
        pct=round(100 * hits / n, 3),
        mean_target=round(mean(x["k"] for x in rows), 3),
        mean_ready=round(mean(x["ready"] for x in rows), 3),
        target_days=dict(sorted(Counter(x["k"] for x in rows).items())),
        loan_node_days=sum(x["on_loan"] for x in rows),
        short_days=sum(x["owed"] > 0 for x in rows),
        misses=[
            [x["day"], x["arrivals"] - x["hits"]]
            for x in rows
            if x["hits"] < x["arrivals"]
        ],
    )


def run(exe):
    events = spans()
    cutoff = SPLIT * DAY
    assert len(events) == 297 and sum(a < cutoff for a, _ in events) == 139
    summary = {}
    detail = []
    for hours in (1, 6, 24, 168, None):
        period = [(a, min(a + hours * old.HOUR, b) if hours else b) for a, b in events]
        req = [(a, b, i) for i, (a, b) in enumerate(period)]
        # Only use the first 139 arrivals to choose a fixed budget.
        k = next(
            i
            for i in range(1, 140)
            if old.serve(req[:139], i, cutoff)[0] * 10000 >= 139 * GOAL
        )
        row = dict(pool=k)
        for size in (1, 2, k):
            key = "fixed" + str(size)
            row[key] = stats(service(period, k, size))
            if size == k:
                assert old.serve(req, k, cutoff)[1] == row[key]["hits"]
        for window in (14, 30, 60):
            # The event feeds day d's score only after the cut, never the histogram at d.
            history = [x for x in timeline(hours, window, events) if x[0] >= SPLIT]
            targets = forecast(exe, history)
            daily = service(period, k, targets)
            row["rolling" + str(window)] = stats(daily)
            if window == HORIZON:
                for item, (d, bins, active, arrivals) in zip(
                    daily, history, strict=True
                ):
                    assert d == item["day"] and len(arrivals) == item["arrivals"]
                    detail.append(
                        dict(
                            hours=hours or "repair",
                            past_samples=sum(bins),
                            histogram="|".join(map(str, bins)),
                            **item,
                        )
                    )
                for duration in (3, 7):
                    row[f"lease{duration}d"] = stats(
                        service(period, k, targets, duration)
                    )
                for goal in (9500, 10000):
                    row[f"goal{goal}"] = stats(
                        service(period, k, forecast(exe, history, goal))
                    )
        summary[str(hours or "repair")] = row
    return summary, detail


def main(write):
    with tempfile.TemporaryDirectory() as tmp:
        data, detail = run(compile_controller(Path(tmp), "q34"))
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=list(detail[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(detail)
    for file, text in [
        ("q34-history.json", json.dumps(data, indent=2) + "\n"),
        ("q34-daily.csv", table.getvalue()),
    ]:
        p = ROOT / "results" / file
        if write:
            p.write_text(text)
        assert p.read_text() == text
    for h, r in data.items():
        print(h, "pool", r["pool"], "rolling", r["rolling30"])
        print("hits", {k: v["hits"] for k, v in r.items() if k != "pool"})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    main(parser.parse_args().write)
