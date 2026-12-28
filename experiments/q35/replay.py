"""Hold observed timing fixed. Remove one signal at a time, without rescheduling."""

from adapters.metastack.pressure import DemandWindow
from experiments.q33.verify import rows, slog, only, target
from experiments.q34.backtest import quantile
from experiments.q35.config import WIDTH, WAVES


def observe(d):
    log = (d / "controller.log").read_text()
    arrivals = slog(log, "SOP_ASYNC demand ")
    returned = {r["request"]: int(r["ms"]) for r in slog(log, "SOP_ASYNC refill ")}
    events = []
    for i in range(len(WAVES)):
        f = d / f"w{i}"
        mark = target(rows(f / "events.jsonl"), "arrival", "b")["mono"] // 1_000_000
        events.append((mark, "probe", i, False))
        for key in ("a", "c"):
            cap = rows(f / key / "capacity.jsonl")
            nonce = cap[0]["request"]["request_id"]
            (a,) = [r for r in arrivals if r["request"] == nonce]
            local = a["node"] != "none"
            ready = only(cap, "local" if local else "readback")["mono"] // 1_000_000
            assert int(a["ms"]) <= ready < returned[nonce]
            events.extend(
                [
                    (int(a["ms"]), "need", nonce, local),
                    (ready, "delivery", nonce, local),
                    (returned[nonce], "refill", nonce, local),
                ]
            )
    return sorted(events, key=lambda x: x[0])


def shadow(events, width=WIDTH, *, public_only=False, close_on_delivery=False):
    h = DemandWindow(width)
    depths, targets = [], []
    close = "delivery" if close_on_delivery else "refill"
    for ms, op, key, local in events:
        if public_only and local:
            continue
        if op == "probe":
            targets.append(min(2, quantile(h.histogram(ms))))
        elif op == "need":
            depths.append(h.need(ms, key))
        elif op == close:
            h.restore(ms, key)
    assert not h.active
    return dict(samples=len(depths), overlaps=depths.count(2), protected=targets)


def diagnostic(d):
    events = observe(d)
    return dict(
        actual=shadow(events),
        public_only=shadow(events, public_only=True),
        close_on_delivery=shadow(events, close_on_delivery=True),
        by_width_ms={
            str(w): shadow(events, w)["protected"]
            for w in (45000, WIDTH, 90000, 130000)
        },
    )
