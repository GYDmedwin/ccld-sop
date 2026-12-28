"""Offline auditor checks. No synthetic trace counts as a live execution."""

from dataclasses import asdict

import pytest

from ccld_sop.benefit import Forecast, Rates, compare
from experiments.hybrid_grant import verify_stream as audit


def test_crosshost_bound_excludes_both_edges_and_partial_local_updates():
    ranks = [{s: dict(mono=10 * s + r) for s in range(1, 8)} for r in range(8)]
    overlap = audit._interval(ranks, 12, 66)
    assert overlap["first"] == 2 and overlap["last"] == 5
    assert overlap["retained_common_before"] == 0
    assert overlap["retained_common_after"] == 5
    assert overlap["retained_common_advanced"] == 5
    partial = audit._interval(ranks, 12, 19)
    assert partial["retained_updates"] == 0
    assert partial["retained_common_advanced"] == 1
    assert (
        overlap["retained_updates"] == 4 and overlap["all_rank_updates_at_least"] == 2
    )
    assert not audit._interval(ranks, 12, 28)["all_rank_updates_at_least"]
    with pytest.raises(AssertionError):
        audit._interval(ranks, 30, 12)


def test_pricing_uses_latest_reported_save_and_replays_only_unprotected_work():
    workers = {
        r: [
            dict(
                event="update",
                step=i,
                mono=i * (250_000_000 if i <= 40 else 1_000_000_000),
            )
            for i in range(1, 181)
        ]
        for r in range(16)
    }
    saved = {
        s: {r: dict(mono=s * 1_000_000_000 + 1) for r in workers} for s in (89, 153)
    }
    checkpoints = [dict(step=s, mono=s * 1_000_000_000 + 2) for s in saved]
    rates = Rates(before=2048, current=512, fast_window=512)
    forecast = Forecast(observations=2, typical=2048, low=2048)

    def decision(ckpt):
        redo = (165 - ckpt) * 512
        calc = compare(rates, 30 * 512, 0, 18, redo, forecast)
        price = dict(
            from_step=ckpt,
            window=[122, 153],
            tokens_per_update=512,
            rates=asdict(rates),
            forecast=asdict(forecast),
            remaining_tokens=30 * 512,
            ready_in_s=0,
            redo_now_tokens=redo,
            pause_s=18,
            handover=dict(slow=18),
            verdict="optional_gain" if calc.worthwhile else "no_robust_gain",
            **asdict(calc),
        )
        return dict(
            common=165,
            mono=165_500_000_000,
            request="a",
            checkpoint=ckpt,
            benefit=price,
        )

    def evaluate(row, saves):
        (result,) = audit._prices([row], workers, saved, 195, saves)
        return result

    old, new = decision(89), decision(153)
    assert evaluate(old, checkpoints[:1])["net_s"] < 0
    with pytest.raises(AssertionError):
        evaluate(old, checkpoints)
    assert evaluate(new, checkpoints)["net_s"] > 0
    assert evaluate(new, checkpoints)["replay"] == 12
    new["benefit"]["redo_now_tokens"] = 0
    with pytest.raises(AssertionError):
        evaluate(new, checkpoints)


def test_reinspection_must_match_released_node_and_generation():
    reading = dict(
        kfd=0,
        vram_mib=[2] * 8,
        ports={str(i): dict(state="4: ACTIVE", lid="0x11") for i in range(4)},
    )
    chain = [
        dict(event="inspection", node="h3", round=8, mono=8),
        dict(
            event="ready",
            node="h3",
            round=8,
            mono=11,
            reading=reading,
            reply="SOP2/READY/0",
        ),
    ]
    rpc = [
        dict(op="check", args=["v3"], result=8, start=6, end=7),
        dict(op="result", args=["v3", 8, True], result="SOP2/READY/0", start=9),
    ]
    assert audit._ready(chain, rpc, "h3", "v3", 5) > 0
    rpc[-1]["args"][1] = 7
    with pytest.raises(ValueError):
        audit._ready(chain, rpc, "h3", "v3", 5)
