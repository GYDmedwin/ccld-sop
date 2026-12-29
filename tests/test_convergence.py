"""Close the communication and optional-quote boundaries using the live adapters."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

import pytest

from tests.test_cm import task
from tests.test_flight_job import ready
from tests.test_elastic_return import reduced, review
from adapters.flight import FlightHealth
from experiments.convergence.replay import (
    exercise,
    source_for,
    recorded_quotes,
    quote_calls,
)
from tools.replay_cm import OUTPUT


@pytest.mark.parametrize("mode", ["flight", "boundary"])
def test_sequential_socket_grants(mode):
    if not (source_for(mode) / "manifest.json").exists():
        pytest.skip("requires the original mixed-parallel archive")
    with TemporaryDirectory(dir="/tmp") as temp:
        evidence = exercise(Path(temp), mode)
    assert len(set(evidence["grants"])) == 2
    assert evidence["duplicate_refusals"] == 4


@pytest.mark.parametrize(
    "missing", ["delivery", "progress", "journal", "foreign", "damaged", "same"]
)
def test_new_command_needs_independent_verified_execution(ready, missing):
    p, report = ready
    first = p.reroute(report)
    health = p.inbox._transport_health
    for rank in (0, 1):
        health.edges[43, rank] = health.edges[42, rank]
    health.expected = None
    health.confirmed = first["request"] if missing != "delivery" else None
    p.reports.last = NS(
        operation=first["request"][:16],
        result="applied" if missing == "progress" else "resumed",
    )
    if missing in ("journal", "damaged", "foreign"):
        path = p.root / "reroute.jsonl"
        if missing == "journal":
            path.write_text("")
        elif missing == "damaged":
            with path.open("a") as out:
                out.write('{"request":')
        else:
            p.inbox.binding["attempt"] = "another"
    next_report = dict(
        report,
        **p.inbox.binding,
        cid=42 if missing == "same" else 43,
        seq=66,
        completed=65
    )
    assert p.reroute(next_report)["action"] == "WAIT"
    assert not health.expected


def test_cold_observer_cannot_assume_execution_from_journal(ready):
    p, report = ready
    reply = p.reroute(report)
    obs = FlightHealth.from_command(p)
    assert obs.expected[-1] == reply["request"] and obs.confirmed is None
    assert obs.assess(p.view)["transport"] == "unconfirmed"
    assert p.reports.last is None


@pytest.mark.parametrize("step,ask", [(169, True), (170, False), (171, False)])
def test_instantaneous_delivery_bound(tmp_path, step, ask):
    with reduced(tmp_path) as session:
        _, result = review(session, step)
        assert bool(session.pending) == ask
        assert result["verdict"] == ("no_offer" if ask else "too_late")
        assert not session.move and not session.grant


def test_price_can_change_in_same_window(tmp_path):
    with reduced(tmp_path) as session:
        assert review(session, 180)[1]["verdict"] == "too_late"
        session.profile["pause_s"] = 10
        assert review(session, 180)[1]["verdict"] == "no_offer"
        assert session.pending


def test_no_usable_prior_keeps_quote_path(tmp_path):
    with reduced(tmp_path) as session:
        session.profile.pop("pause_s")
        session.profile.update(
            profile="same",
            history=[
                dict(attempt="run", profile="same", kind="replacement", pause_s=40),
                dict(
                    attempt="other", profile="different", kind="replacement", pause_s=70
                ),
            ],
        )
        review(session, 180)
        assert session.pending
        session.pending[1].result(timeout=3)
        session.profile["history"].append(
            dict(attempt="other", profile="same", kind="replacement", pause_s=40)
        )
        assert review(session, 190)[1]["verdict"] == "too_late"
        assert not session.pending and session.port.quote.call_count == 1


def test_archived_windows():
    if not (OUTPUT / "CCLD-JobCluster/late-grant-live/runs/late1.out.tgz").exists():
        pytest.skip("requires late grant archives")
    for case in recorded_quotes():
        with TemporaryDirectory() as root:
            result = quote_calls(Path(root), case, ["a", "b"])
        assert (result["before"], result["after"]) == {
            "late1": (14, 0),
            "history2": (72, 29),
        }[case["name"]]
        assert all(
            (x["stay_s"] <= case["pause"]) == (x["step"] in result["skipped"])
            for x in case["windows"]
        )
