"""Only statistically reserved capacity may rely on a compatible review forecast."""

from subprocess import check_output

import pytest

from tools.controller_fixture import compile_controller


@pytest.fixture(scope="module")
def controller(tmp_path_factory):
    return compile_controller(tmp_path_factory.mktemp("cover"), "../tests/cover")


@pytest.fixture(scope="module")
def control(tmp_path_factory):
    return compile_controller(
        tmp_path_factory.mktemp("control"), "../tests/cover/control"
    )


def decision(binary, case="at_limit", limit="5000"):
    return check_output([binary, case, limit], text=True).strip()


@pytest.mark.parametrize(
    "case,expected",
    [
        ("at_limit", "move"),
        ("slow", "held"),
        ("rolling", "move"),
        ("unknown", "held"),
        ("overdue", "held"),
        ("cold", "held"),
        ("expired_history", "held"),
        ("fixed", "held"),
        ("incompatible", "held"),
        ("current_incompatible", "held"),
        ("failed", "held"),
        ("new_round", "held"),
        ("bound", "held"),
        ("swapped", "held"),
        ("referral", "held"),
        ("drain", "held"),
        ("busy", "held"),
        ("ordinary", "held"),
        ("peer", "held"),
        ("legacy", "held"),
        ("hard", "hard"),
        ("hard_elsewhere", "held"),
        ("delay", "rechecked"),
        ("check_failure", "quarantined"),
    ],
)
def test_live_cover(controller, case, expected):
    assert decision(controller, case) == expected


@pytest.mark.parametrize("limit", ["default", "0", "-1", "5000ms", "4999", "unlimited"])
def test_strict_by_default(controller, limit):
    assert decision(controller, limit=limit) == "held"


@pytest.mark.parametrize(
    "case,expected",
    [
        ("unknown", "move"),
        ("slow", "move"),
        ("fixed", "held"),
        ("cold", "held"),
        ("current_incompatible", "held"),
        ("hard", "hard"),
        ("ordinary", "held"),
        ("peer", "held"),
    ],
)
def test_unbounded_control_only_changes_time_check(control, case, expected):
    assert decision(control, case, "unlimited") == expected
