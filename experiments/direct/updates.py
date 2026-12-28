"""Offline audit of the launcher study. Never staged in a training process.

Use the independent scalar reference for both the accepted work and any
discarded tail. A restart credits the original branch only up to the checkpoint
the new workers actually loaded.
"""

from math import ceil
from pathlib import Path

from experiments.q32.verify import find, get, only, ordinary, pair, rows, slog


def _workers(folder):
    return [rows(folder / f"worker-{r}.jsonl") for r in (0, 1)]


def _verify_repair(folder, ref):
    streams = _workers(folder)
    for r, event in enumerate(("peer_eof", "reconnected")):
        switch = only(rows(folder / f"transport-{r}.jsonl"), event)
        assert switch["rank"] == r and switch["peer"] == 1 - r
        assert switch["worker_pid"] == get(folder / f"ready-{r}.json")
        assert switch["local_shutdown"] is bool(r) and switch["lane"] == 1
        assert switch["seq"] == 41 and switch["digest"] == ref[41]["gradient"]
        step = find(streams[r], "update")[40]
        assert step["begin"] < switch["mono"] < step["mono"]


def _replacement(a, init, ref, pre):
    new = a / "next"
    plan = get(a / "retire.json")
    assert get(new / "allocation.json") == dict(plan, updates=init["updates"])
    assert plan["epoch"] == init["epoch"] + 1 == 1
    assert plan["request"] and plan["attempt"] == init["attempt"]
    assert plan["job"] == init["job"]
    kept, replaced = plan["hosts"]
    assert kept == init["hosts"][0] and replaced not in init["hosts"]

    cp = plan["checkpoint"]
    assert 0 < cp <= get(a / "saved.json") <= max(pre)
    assert cp % 8 == 0 and not (init.get("withhold") and 72 < cp < 168)
    done = [get(a / f"done-{r}.json") for r in (0, 1)]
    assert all(
        d["step"] == max(pre) and d["state"] == ref[max(pre)]["state"] for d in done
    )
    assert len({d["pid"] for d in done}) == 2
    retired = max(row["mono"] for row in done)
    assert retired >= pre[max(pre)]

    post = pair(new, ref)
    assert min(post) == cp + 1 and max(post) == init["updates"]
    proofs = [get(new / f"proof-{r}.json") for r in (0, 1)]
    assert len({p["pid"] for p in proofs}) == 2
    if (a / "launcher.jsonl").is_file():
        log = rows(a / "launcher.jsonl")
        last = only(log, "retired")
        resumed = only(log, "resumed")
        assert last["last"] == done and resumed["proofs"] == proofs
        assert retired <= last["mono"] < post[cp + 1]
        assert max(p["mono"] for p in proofs) <= resumed["mono"]
        assert (
            resumed["mono"]
            < only(log, "verified")["mono"]
            < only(log, "release")["mono"]
        )
    for r, stream in enumerate(_workers(new)):
        restored = only(stream, "restored")
        first = find(stream, "update")[0]
        proof = proofs[r]
        assert retired < restored["mono"] < first["begin"]
        assert restored["host"] == proof["host"] == plan["hosts"][r]
        assert proof["rank"] == r and proof["pid"] == first["worker_pid"]
        assert proof["pid"] not in {d["pid"] for d in done}
        assert all(proof[k] == plan[k] for k in ("job", "attempt", "epoch", "request"))
        assert proof["step"] == first["step"] == cp + 1
        assert (
            proof["state"] == first["state"] and proof["gradient"] == first["gradient"]
        )
        assert first["mono"] <= proof["mono"] <= get(new / f"done-{r}.json")["mono"]

    return [pre[i] for i in range(1, cp + 1)] + list(post.values()), max(pre) - cp


def inspect(folder: Path, ref) -> tuple[list[int], list[int], int]:
    """Return A's and B's retained update times and A's discarded step count."""
    a = folder / "a"
    init = get(a / "allocation.json")
    pre = pair(a, ref)
    assert init["epoch"] == 0 and min(pre) == 1 and max(pre) <= init["updates"]
    _verify_repair(a, ref)
    if (a / "next").is_dir():
        retained, replayed = _replacement(a, init, ref, pre)
    else:
        assert not (a / "retire.json").exists()
        retained, replayed = list(pre.values()), 0
    arrivals = ordinary(folder / "b", ref)
    assert len(retained) == init["updates"] and arrivals
    for times in (retained, arrivals):
        assert all(a_ns < b_ns for a_ns, b_ns in zip(times, times[1:]))
    return retained, arrivals, replayed


def _accepted(controller, job):
    """Decode the two lines that the native controller logs per accepted MOVE2."""
    primary = slog(controller, "SOP_ASYNC price ")
    typical = slog(controller, "SOP_ASYNC typical ")
    for row, other in zip(primary, typical, strict=True):
        assert row["job"] == other["job"] == job
        assert all(row[k] == other[k] for k in ("request", "ms", "basis_ms"))
        yield row["request"], dict(
            update=int(row["step"]),
            remaining=int(row["left"]),
            replay=int(row["redo"]),
            fast_us=int(row["fast_us"]),
            stay_us=int(row["stay_us"]),
            pause_ms=int(row["pause"]),
            typical_fast_us=int(other["fast_us"]),
            typical_stay_us=int(other["stay_us"]),
            typical_pause_ms=int(other["pause"]),
        )


def recount(folder: Path) -> int:
    """Reconstruct all sent prices without running any launcher pricing code."""
    a = folder / "a"
    init = get(a / "allocation.json")
    log = a / "launcher.jsonl"
    sent = [
        x
        for x in (rows(log) if log.exists() else [])
        if x["event"] in ("offer_price", "revise")
    ]
    accepted = list(_accepted((folder / "controller.log").read_text(), init["job"]))
    if not sent:
        assert not accepted
        return 0

    streams = [find(stream, "update") for stream in _workers(a)]
    for r, stream in enumerate(streams):
        pid = get(a / f"ready-{r}.json")
        for i, row in enumerate(stream, 1):
            assert row["step"] == i and row["samples"] == i * 6
            assert row["rank"] == r and row["worker_pid"] == pid
            if i > 1:
                assert row["mono"] > stream[i - 2]["mono"]

    # Calibration is an independently run pair of placements. The profile
    # carries one sample for this experiment, distinct from this job attempt.
    profile = init["profile"]
    (sample,) = profile["history"]
    assert sample["attempt"] and sample["attempt"] != init["attempt"]
    assert sample["kind"] == "replacement" and sample["profile"] == profile["profile"]
    assert sample["after_tps"] > 0 and sample["before_tps"] > 0
    assert sample["pause_s"] >= 0
    # Each rank measures its own intervals. Do not subtract cross-rank clocks.
    before = max(s[39]["mono"] - s[15]["mono"] for s in streams) / 24000
    fast = ceil(before / (sample["after_tps"] / sample["before_tps"]))
    pause = ceil(sample["pause_s"] * 1000)
    latest = get(a / "saved.json")
    issued = set()
    for event in sent:
        ticket, work = event["ticket"], event["work"]
        assert bool(ticket) and all(type(v) is int for v in work.values())
        assert (event["event"] == "offer_price") == (ticket not in issued)
        issued.add(ticket)
        step = work["update"]
        assert 73 <= step < init["updates"]
        cp = event["saved"]
        assert event["source"] == init["hosts"][1]
        assert 0 < cp <= min(step, latest) and cp % 8 == 0
        assert not (init.get("withhold") and 72 < cp < 168)
        assert all(s[step - 1]["mono"] <= event["mono"] for s in streams)
        stay = max(s[step - 1]["mono"] - s[step - 17]["mono"] for s in streams) // 16000
        assert stay > max(before, fast)
        assert (
            stay * (init["updates"] - step)
            > fast * (init["updates"] - cp) + pause * 1000
        )
        assert work == dict(
            update=step,
            remaining=init["updates"] - step,
            replay=step - cp,
            fast_us=fast,
            stay_us=stay,
            pause_ms=pause,
            typical_fast_us=fast,
            typical_stay_us=stay,
            typical_pause_ms=pause,
        )

    # A revision concurrent with an offer can be ignored. Accepted messages
    # must be a subsequence of sent messages, including every first quote.
    wire = iter((x["ticket"], x["work"]) for x in sent)
    for price in accepted:
        assert price in wire
    assert issued == {ticket for ticket, _ in accepted}
    return len(sent)
