"""Verify the rank-0 permit and each standby path independently of Job timing."""

import json

import pytest

from experiments.job_gate import flight_score, receiver_score as audit
from tests.test_eager_score import timed


def capture(mode="probe", *, helpers=None, controlled=False, woke=199):
    trace, _, request, _, command, wc = timed(controlled=controlled)
    command["request"] = "ab" * 16
    if helpers is None:
        helpers = 2 if mode == "fan" else 0

    def mark(t):
        return dict(mono=t, cpu=t // 3, wait=0, nvcsw=t // 100, nivcsw=0)

    points = {k: mark(t) for k, t in zip(audit.POINTS, (170, woke, 220, 230, 240, 300))}
    intervals = [
        [(241, 260), (261, 280), (282, 299)],
        [(241, 260), (245, 280), (282, 299)],
        [(241, 270), (245, 280), (260, 290)],
    ][helpers]
    record = dict(
        cid=55,
        seq=14,
        pid=23,
        rank=0,
        request=command["request"],
        bytes=56,
        fan=mode == "fan",
        helpers=helpers,
        polls=3,
        reads=2,
        points=points,
        paths=[
            dict(lane=i, begin=mark(a), end=mark(b), ok=True)
            for i, (a, b) in enumerate(intervals, 1)
        ],
    )
    return (trace, mode, request, 305, command, wc), record


@pytest.mark.parametrize("woke", [199, 205, 219])
def test_listener_finish_is_a_signed_offset_and_poll_includes_job_time(woke):
    args, record = capture(woke=woke)
    metrics, details = audit.dispatch(*args, record=record)
    assert not details["sample_on_main"]
    assert metrics["finish_to_woke_ms"] == (woke - 205) / 1e6
    assert metrics["poll_ms"] == (woke - 170) / 1e6
    post_wake = (
        sum(metrics[k + "_ms"] for k in audit.STAGES[1:]) + metrics["checked_to_approved_ms"]
    )
    assert post_wake + metrics["finish_to_woke_ms"] == pytest.approx(
        metrics["finish_to_approved_ms"]
    )
    assert metrics["request_to_submitted_ms"] + metrics["poll_ms"] + post_wake == pytest.approx(
        (305 - args[2]) / 1e6
    )


@pytest.mark.parametrize(
    "mode,helpers,union,overlap",
    [("probe", 0, 55, 0), ("fan", 0, 55, 0), ("fan", 1, 56, 15), ("fan", 2, 49, 35)],
)
def test_union_counts_each_instant_once_including_partial_fallback(mode, helpers, union, overlap):
    args, record = capture(mode, helpers=helpers)
    metrics, details = audit.dispatch(*args, record=record)
    assert metrics["query_union_ms"] == union / 1e6
    assert metrics["query_overlap_ms"] == overlap / 1e6
    assert metrics["recheck_uncovered_ms"] == (60 - union) / 1e6
    assert details["receiver"]["helpers"] == helpers
    for path in details["receiver"]["paths"]:
        assert path["wall_ms"] == metrics[f"query_{path['lane']}_ms"]


def test_counters_are_thread_local_optional_and_not_estimated_from_wall_time():
    args, record = capture("fan")
    record["points"]["woke"].update(wait=-1, nivcsw=-1)
    record["paths"][0]["begin"].update(cpu=-1)
    record["paths"][1]["begin"].update(cpu=0)
    record["paths"][1]["end"].update(cpu=36, wait=3, nvcsw=4)
    _, details = audit.dispatch(*args, record=record)
    stages = details["receiver"]["stages"]
    assert stages["poll"]["wait_ms"] is None and stages["recv"]["nivcsw"] is None
    assert stages["close"]["wait_ms"] == 0
    a, b, _ = details["receiver"]["paths"]
    assert a["cpu_ms"] is None
    assert b["cpu_ms"] > b["wall_ms"] and b["wait_ms"] == 3e-6 and b["nvcsw"] == 2


@pytest.mark.parametrize(
    "change",
    [
        {"request": "bb" * 16},
        {"cid": 1},
        {"pid": 99},
        {"rank": 1},
        {"seq": 13},
        {"fan": True},
        {"helpers": 1},
        {"polls": 1},
        {"reads": 0},
        {"bytes": 55},
    ],
)
def test_only_matching_complete_permit_is_eligible(change):
    args, record = capture()
    record.update(change)
    with pytest.raises(AssertionError):
        audit.dispatch(*args, record=record)


@pytest.mark.parametrize("case", ["missing", "failed", "duplicate", "late", "overlap", "cpu"])
def test_three_successful_queries_must_fit_the_observed_execution(case):
    args, record = capture()
    paths = record["paths"]
    if case == "missing":
        paths.pop()
    elif case == "failed":
        paths[1]["ok"] = False
    elif case == "duplicate":
        paths[2]["lane"] = 1
    elif case == "late":
        paths[2]["end"]["mono"] = 301
    elif case == "overlap":
        paths[0]["end"]["mono"] = 262
    else:
        paths[2]["end"]["cpu"] = 0
    with pytest.raises(AssertionError):
        audit.dispatch(*args, record=record)


@pytest.mark.parametrize(
    "point,t", [("submitted", 100), ("woke", 194), ("closed", 219), ("checked", 306)]
)
def test_each_stage_must_be_ordered_relative_to_the_same_grant(point, t):
    args, record = capture()
    record["points"][point]["mono"] = t
    with pytest.raises(AssertionError):
        audit.dispatch(*args, record=record)


def test_both_modes_must_preserve_eager_dispatch_and_natural_arrival():
    args, record = capture("fan", controlled=True)
    with pytest.raises(AssertionError, match="natural arrival"):
        audit.dispatch(*args, record=record)
    args, record = capture("probe")
    args[0][0]["mode"] = "probe"
    with pytest.raises(AssertionError):
        audit.dispatch(*args, record=record)


def test_pairing_and_loading_use_the_same_batch_and_suffix(tmp_path, monkeypatch, capsys):
    def flight(path, mode):
        assert mode == "job"
        return dict(
            trial=path.name,
            batch=tmp_path.name,
            attempt="100.1." + str(len(path.name)),
            hosts=("a", "b"),
            sequence=14,
            replay_bytes=2048,
            prefix_loss_sha256="prefix",
            loss_sha256="loss",
            model_optimizer_sha256="model",
            metrics={},
        )

    monkeypatch.setattr(flight_score, "trial", flight)
    monkeypatch.setattr(flight_score, "outer", lambda folder, group: {})
    monkeypatch.setattr(audit.base, "observations", lambda path: (dict(post_loss_pct=2), {}))
    roots = [tmp_path / "result" / name for name in ("node-0", "node-1")]
    for root in roots:
        for name in ("probe1", "fan2"):
            (root / name).mkdir(parents=True)
        for name in ("build.sha256", "plugin.sha256", "inputs.sha256"):
            (root / name).write_text("manifest")
    for name in ("probe1", "fan2"):
        (trace, _, request, approved, command, wc), record = capture(name[:-1])
        files = {
            "transport-0": [
                dict(event="job_request", mono=request),
                dict(event="job_approved", mono=approved),
            ],
            "receiver-0": [record],
            "dispatch": trace,
            "reroute": [command],
            "rdma-0": [wc],
        }
        for stem, rows in files.items():
            (roots[0] / name / (stem + ".jsonl")).write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(AssertionError, match="unpaired trial"):
        audit.score([tmp_path])
    audit.main(["--incident", str(roots[0] / "probe1")])
    assert json.loads(capsys.readouterr().out)["trial"] == "probe1"
    with pytest.raises(SystemExit):
        audit.main(["--incident", str(roots[0])])
    for root in roots:
        (root / "fan2").rename(root / "fan1")
    result = audit.score([tmp_path])
    assert result["arrival"] == "natural"
    assert result["counts"]["fan"]["helpers"] == {2: 1}
    assert result["matched"]["median"]["query_overlap_ms"] == 35e-6
