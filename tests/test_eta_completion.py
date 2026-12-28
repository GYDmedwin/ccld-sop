"""Eligibility, delayed progress and sensitivity of the actual C extension."""

import subprocess
import pytest
from tools.controller_fixture import compile_controller


@pytest.fixture(scope="module")
def controller(tmp_path_factory):
    return compile_controller(tmp_path_factory.mktemp("eta_live"), "eta_live")


def pick(
    c,
    *,
    mode=2,
    review=0,
    cycle=4000,
    deny=0,
    life=30000,
    left=168,
    replay=0,
    fast=45000,
    slow=157000,
    pause=3600,
    age=0,
    cap=108
):
    values = (
        left,
        replay,
        fast,
        slow,
        pause,
        age,
        86000,
        3100,
        cap,
        cycle,
        review,
        life,
        deny,
    )
    return subprocess.check_output(
        [c, str(mode)], input=" ".join(map(str, values)) + "\n", text=True
    ).strip()


def test_forecast_alone_can_change_the_order(controller):
    # A needs 11.16s. D needs 12.388s. Only the common inspection ETA varies.
    # With D first and a long wait, A can keep training on the old host.
    assert [pick(controller, review=t) for t in (3000, 9000, 14000)] == ["D", "A", "A"]
    assert [pick(controller, mode=0, review=t) for t in (3000, 9000, 14000)] == [
        "D"
    ] * 3
    assert pick(controller, mode=1, review=3000) == "A"


def test_no_history_requires_an_eligible_inspection_or_fallback(controller):
    assert pick(controller, cycle=0) == pick(controller, mode=0) == "D"
    assert pick(controller, cycle=4000) == "A"
    # With enough replay, A benefits from an early grant. Its 12s score is low.
    assert pick(controller, review=3000, replay=55, cycle=0) == "A"
    assert pick(controller, review=3000, replay=55, cycle=0, life=3000) == "D"


@pytest.mark.parametrize("deny", [1, 3])
def test_drain_or_other_ownership_cannot_supply_a_common_opportunity(controller, deny):
    assert pick(controller, review=3000, deny=deny) == "A"
    assert pick(controller, review=3000, deny=deny, cycle=0) == "D"


@pytest.mark.parametrize("deny", [2, 4])
def test_cannot_project_a_broken_source_or_a_private_loan(controller, deny):
    assert pick(controller, deny=deny) == "D"


def test_zero_short_gain_can_still_be_a_profitable_move(controller):
    assert pick(controller, left=230, replay=120, cap=80, mode=0) == "D"
    assert pick(controller, left=230, replay=120, cap=80, mode=2) == "A"


def test_ongoing_training_can_finish_before_migration(controller):
    assert pick(controller, left=168, age=8000, replay=0, cap=80) == "A"
    # At 11 seconds staying takes 15.39 s, moving takes 11.16 s.
    # Serving D now finishes both before D could complete as the second job.
    assert pick(controller, left=168, age=11000, replay=0, cap=80) == "D"
    assert pick(controller, left=168, age=18000, replay=0, cap=80) == "D"
    assert pick(controller, left=168, age=27000, replay=0, cap=80) == "D"
