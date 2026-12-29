"""Counterexamples for the Job dispatcher and ongoing training observations."""

import json

import pytest

from experiments.job_gate import urgent_score as audit
from experiments.job_gate.flight_score import paired_changes


def capture(mode="serial", controlled=True):
    def event(phase, start, stop, thread=7, **fields):
        return dict(phase=phase, begin=start, end=stop, thread=thread, cpu=1, **fields)

    probe = 7 if mode == "serial" else 9
    rows = [
        event(
            "listen", 110, 205, ready=110, accept=190, read=191, mode=mode, observe_first=controlled
        ),
        event("tick", 112, 189, common=40, valid=True),
        event("tick", 300, 400, common=96, valid=False),
        event("collect", 112, 114),
        event("relay", 114, 120),
        event("events", 120, 123),
        event("evaluate", 123, 185),
        event("publish", 185, 188),
        event("record", 10, 20, probe),
        event(
            "attach", 180, 181, key=["rdma", 55, 0, "shca_0", 1, "wc_error", 42], observed_ns=20000
        ),
        event("sample", 130, 180, probe, observed_ns=20000),
        event("attach", 182, 183, key=["transport", 55, 14], observed_ns=20000),
    ]
    command = dict(
        report=dict(cid=55, seq=14, dst=0, src=8, status=5, instance="rx", pid=23),
        received_ns=192,
        decided_ns=197,
    )
    wc = dict(
        event="wc_error",
        id=55,
        rank=0,
        peer=8,
        pid=23,
        instance="rx",
        nic="shca_0",
        port=1,
        qp=42,
        code=5,
        vendor_err=0,
        observed_ns=19999,
    )
    return rows, mode, 100, 200, command, wc


def test_real_tick_not_necessarily_blocking_and_exit_not_coverage_loss():
    serial, status = audit.dispatch(*capture())
    assert serial["main_sample_overlap_ms"] == pytest.approx(50e-6)
    assert serial["valid_live_ticks_pct"] == 100 and status["live_ticks"] == 1
    assert status["tick_before_accept"] and status["sample_before_planner"]
    assert serial["request_to_planner_ms"] + serial["planner_to_decided_ms"] + serial[
        "reply_ms"
    ] == pytest.approx(100e-6)
    rows, *args = capture("urgent")
    rows[-3].update(begin=308, end=309)
    rows[-2].update(begin=165, end=260)
    rows[-1].update(begin=310, end=311)
    metrics, status = audit.dispatch(rows, *args)
    assert not status["sample_on_main"]
    assert metrics["sample_overlap_ms"] == pytest.approx(27e-6)
    assert metrics["main_sample_overlap_ms"] == 0
    assert metrics["sample_to_merge_ms"] == pytest.approx(51e-6)


def test_controlled_tick_may_miss_hardware_and_natural_request_can_hit():
    rows, *args = capture("urgent")
    rows[-3].update(begin=308, end=309)
    rows[-2].update(begin=230, end=260)
    rows[-1].update(begin=310, end=311)
    metrics, status = audit.dispatch(rows, *args)
    assert status["observe_first"] and not status["sample_before_planner"]
    assert metrics["sample_overlap_ms"] == 0
    rows, *args = capture("serial", False)
    rows[0].update(ready=189, begin=189)
    rows[1]["begin"] = 80
    rows[-2].update(begin=85)
    metrics, status = audit.dispatch(rows, *args)
    assert status["sample_at_request"] and not status["tick_before_accept"]
    assert metrics["main_sample_overlap_ms"] == pytest.approx(80e-6)


def test_only_the_first_sample_blocks_the_request():
    rows, *args = capture()
    rows[-1].update(begin=280, end=281, observed_ns=20100)
    rows.append(dict(rows[-2], begin=225, end=275, observed_ns=20100))
    metrics, status = audit.dispatch(rows, *args)
    assert not status["shared_sample"] and status["rdma_merged_before_planner"]
    assert metrics["request_to_rdma_merge_ms"] == pytest.approx(81e-6)
    assert metrics["request_to_merge_ms"] == pytest.approx(181e-6)
    assert metrics["rdma_overlap_ms"] == pytest.approx(50e-6)


@pytest.mark.parametrize(
    "index,change",
    [
        (0, dict(accept=195)),
        (0, dict(mode="urgent")),
        (1, dict(valid=False)),
        (-3, dict(key=["rdma", 55, 0, "shca_0", 1, "wc_error", 41])),
        (-2, dict(thread=9)),
        (-1, dict(thread=9)),
        (-1, dict(key=["transport", 55, 15])),
        (-1, dict(observed_ns=19999)),
        (-1, dict(begin=170)),
    ],
)
def test_reject_misattribution_and_missing_live_coverage(index, change):
    rows, *args = capture()
    rows[index].update(change)
    with pytest.raises((AssertionError, ValueError)):
        audit.dispatch(rows, *args)


def test_gap_requires_common_progress_excludes_startup_and_incomplete_repair():
    rows = [
        dict(wall_ns=t * 1000000, common=step)
        for t, step in [
            (0, 0),
            (1000, 1),
            (1030, 40),
            (1070, 40),
            (1090, None),
            (1160, 42),
            (1240, 96),
        ]
    ]
    metrics, details = audit.progress(rows)
    assert details["max_gap_interval"] == [40, 42]
    assert metrics["history_fault_gap_ms"] == metrics["history_max_gap_ms"] == 130
    with pytest.raises(AssertionError):
        audit.progress(rows[:-1])


def test_recompute_grades_from_rank_spans_and_collectives(monkeypatch):
    monkeypatch.setattr(audit, "rate", lambda workers, a, b: 512e3 / 10)

    def window(a, b):
        w = dict(first=a, last=b, step_ms=10, dp_ms={"0-8": 5 if a == 17 else 10})
        if a > 17:
            w.update(step_loss=0, dp_loss={"0-8": 0.5})
        return w

    status = dict(
        reference=window(17, 40),
        windows=[window(42, 57), window(58, 73), window(74, 89)],
        training="stable",
        communication={"0-8": "degraded"},
    )
    dp = {"0-8": {step: 5 if step < 41 else 10 for step in range(1, 97)}}
    audit.performance(status, {}, dp)
    with pytest.raises(AssertionError):
        audit.performance(dict(status, training="degraded"), {}, dp)
    status["windows"][0]["dp_ms"]["0-8"] = 8
    with pytest.raises(AssertionError):
        audit.performance(status, {}, dp)


def test_compare_pairs_by_suffix_not_order_and_separate_arrivals(tmp_path, monkeypatch):
    def run(mode, suffix, elapsed, tps):
        return dict(
            mode=mode,
            batch="a",
            trial=f"{mode}{suffix}",
            hosts=("a", "b"),
            attempt="123.45.67",
            replay_bytes=256,
            sequence=12,
            metrics=dict(job_roundtrip_ms=elapsed, warmed_tps=tps),
        )

    pairs = paired_changes(
        [
            run("serial", 1, 10, 100),
            run("urgent", 1, 5, 105),
            run("urgent", 2, 4, 100),
            run("serial", 2, 5, 100),
        ],
        audit.TRIAL,
        audit.MODES,
    )
    assert pairs["median"]["job_roundtrip_ms"] == -3
    assert pairs["median"]["warmed_tps_pct"] == pytest.approx(2.5)
    assert pairs["deltas"][1]["order"] == ["urgent", "serial"]

    folders = [tmp_path / name for name in ["controlled", "natural", "natural2"]]
    for folder in folders:
        path = folder / "result/node-0/serial1"
        path.mkdir(parents=True)
        (path / "dispatch.jsonl").write_text(
            json.dumps(dict(phase="listen", observe_first=folder == folders[0]))
        )
    monkeypatch.setattr(audit, "score", lambda group: dict(arrival=group[0].name, count=len(group)))
    results = audit.compare(folders)
    assert results["controlled"]["count"] == 1 and results["natural"]["count"] == 2


def test_pair_scoring_validates_shared_build_and_separate_coverage(tmp_path, monkeypatch):
    def fake_trial(path):
        mode = audit.TRIAL.fullmatch(path.name)[1]
        serial = mode == "serial"
        return dict(
            mode=mode,
            trial=path.name,
            batch=tmp_path.name,
            hosts=("a", "b"),
            attempt=f"100.1.{1 if serial else 2}",
            sequence=1281,
            replay_bytes=2048,
            prefix_loss_sha256="prefix",
            loss_sha256="loss",
            model_optimizer_sha256="model",
            dispatch=dict(
                observe_first=True, tick_before_accept=True, sample_before_planner=serial
            ),
            metrics=dict(
                valid_live_ticks_pct=60 if serial else 55,
                valid_after_first_pct=100,
                post_loss_pct=2,
                sample_overlap_ms=40 if serial else 0,
                main_sample_overlap_ms=40 if serial else 0,
            ),
        )

    monkeypatch.setattr(audit, "trial", fake_trial)
    monkeypatch.setattr(audit.flight_score, "outer", lambda folder, group: {})
    roots = [tmp_path / "result" / name for name in ("node-0", "node-1")]
    for root in roots:
        (root / "serial1").mkdir(parents=True)
        for f in ("build.sha256", "plugin.sha256", "inputs.sha256"):
            (root / f).write_text("manifest")
    with pytest.raises(AssertionError, match="unpaired trial"):
        audit.score([tmp_path])
    for root in roots:
        (root / "urgent1").mkdir()
    result = audit.score([tmp_path])
    assert result["arrival"] == "controlled"
    assert result["counts"]["urgent"]["blocking_sample"] == 0
    assert result["matched"]["median"]["valid_live_ticks_pp"] == -5
    assert result["matched"]["median"]["main_sample_overlap_ms"] == -40
    (roots[1] / "inputs.sha256").write_text("changed")
    with pytest.raises(ValueError):
        audit.score([tmp_path])
