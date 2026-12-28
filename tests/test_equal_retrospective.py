"""Prefix-only controls for the same degraded training and placement choices."""

import csv
import io
import json
import pytest

from experiments.equal import retrospective as replay


def report():
    if not replay.RAW.is_dir():
        pytest.skip("requires archived CCLD-Checkpoint-Live controller logs")
    return json.loads((replay.DATA / "checkpoint-live.json").read_text())


def quote(step, ms, checkpoint):
    return dict(
        job=3,
        request="same",
        step=step,
        ms=ms,
        redo=step - checkpoint,
        left=360 - step,
        fast_us=45000,
        stay_us=160000,
        pause=3500,
    )


def test_only_usable_version_changed_without_rate_or_step_change():
    first = quote(73, 100, 72)
    deferred, _ = replay.score([first, quote(128, 8900, 72)], 9000)
    prompt, _ = replay.score([first, quote(128, 8900, 128)], 9000)
    for method in ("step", "clock", "scheduled", "frozen"):
        assert deferred[method] == prompt[method]
    for method in ("CM", "cp_id", "cp_quote"):
        assert deferred[method] < 80 < prompt[method]


def test_minimal_script_ignores_all_later_rates():
    first = quote(73, 100, 72)
    current = quote(128, 8900, 128)
    a, _ = replay.score([first, current], 9000)
    b, _ = replay.score([first, dict(current, stay_us=210000)], 9000)
    assert a["cp_id"] == b["cp_id"] and a["CM"] != b["CM"]
    # A checkpoint may already be further ahead than the original projected clock.
    assert replay.cp_only(first, 0, 128).replay == 0


def test_tie_and_ambiguous_prefix():
    p = dict.fromkeys(replay.METHODS, 80)
    p["ordinary"] = 80
    choices = replay.match({"A": p, "Q": dict(p, CM=81)})
    assert choices["CM"] is None
    assert choices["step"] == "Q"


def test_reject_future_and_mixed_requests():
    p, q = quote(73, 100, 72), quote(80, 900, 80)
    with pytest.raises(AssertionError):
        replay.score([p, q], 899)
    with pytest.raises(AssertionError):
        replay.score([p, dict(q, request="another")], 900)


def test_archive_and_signed_effects():
    files, _ = replay.evaluate(report())

    def rows(table):
        return list(csv.DictReader(io.StringIO(files[table + ".csv"])))

    matches = rows("matches")
    assert len(matches) == 4 and all(
        x["CM"] == x["cp_id"] == x["cp_quote"] for x in matches
    )
    assert all(x["step"] == x["clock"] == "Q" for x in matches)
    assert all(x["scheduled"] == x["frozen"] == "A" for x in matches)
    assert len(rows("pairs")) == 4 * len(replay.WINDOWS) * len(replay.METHODS)
    overall = {
        (x["window"], x["policy"]): x for x in rows("summary") if x["state"] == "all"
    }
    assert float(overall["start36", "step"]["CM_delta_pct"]) == pytest.approx(3.940554)
    assert float(overall["start36", "step"]["CM_minus_queued_first_s"]) > 4
    assert float(overall["start36", "scheduled"]["CM_delta_pct"]) < -4
    for (w, method), r in overall.items():
        if method == "cp_id":
            assert float(r["CM_delta_pct"]) == 0
        if w == "start45":
            assert float(r["CM_minus_updates"]) == float(r["CM_minus_others"])
    published = [
        x
        for x in rows("pairs")
        if x["pair"] == "round1-published"
        and x["window"] == "dispatch12"
        and x["policy"] == "CM"
    ]
    # The old position was 129 but only 128 survived. Do not count replay as new work.
    assert len(published) == 1 and int(published[0]["mover"]) == 179


def test_external_prefixes_are_scores_only():
    if not (replay.ROOT.parent / "outputs/CCLD-E0").is_dir():
        pytest.skip("requires E0 and ETA raw logs")
    cases, _ = replay.external_prefixes()
    assert len(cases) == 27 and all("sps" not in r for r in cases)

    def changed(key):
        return sum((r[key] > r["ordinary"]) != (r["CM"] > r["ordinary"]) for r in cases)

    assert changed("cp_id") == changed("cp_quote") == 0
    assert changed("step") == changed("clock") == 9
