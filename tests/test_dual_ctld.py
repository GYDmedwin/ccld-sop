"""Dual estimates from the saved 448-update run, with a synthetic Slurm clock."""

import subprocess

import pytest

from tools.controller_fixture import compile_controller


@pytest.fixture(scope="module")
def controller(tmp_path_factory):
    return compile_controller(tmp_path_factory.mktemp("dual"), "../tests/dual")


# CCLD-MoveValue/runs/a448/result/node-0/auto1/sealed.json, rounded by Work.
PRICE = (
    "SOP3:MOVE2:aaaaaaaaaaaaaaaa:60000:89:448:0:37089:155332:62834:"
    "37035:155376:42493:v0002:v[0001-0002]"
)


@pytest.mark.parametrize(
    "case,expected",
    [
        ("solo", "A"),
        ("ordinary", "ordinary"),  # A has the higher native priority tier
        ("other_partition", "A"),
        ("peer", "B"),  # a lower-tier move with positive conservative gain
        ("uncertain", "held"),  # neither contender has positive conservative gain
        ("stale_peer", "A"),  # no longer eligible for a move
        ("guard", "held"),
        ("bound", "held"),
        ("hard", "B"),
        ("expire", "closed"),
        ("replay", "held"),
        ("refresh", "held"),
        ("cancel", "closed"),
        ("late_need", "wait=37480"),  # 40.48 s handoff + 2 s check - 5 s
    ],
)
def test_dual_dispatch(controller, case, expected):
    assert (
        subprocess.check_output([controller, case, PRICE], text=True).strip()
        == expected
    )


@pytest.mark.parametrize(
    "old,new,case,expected",
    [
        ("37035", "37090", "invalid", "invalid"),
        ("155376", "155000", "invalid", "invalid"),
        ("42493", "62835", "invalid", "invalid"),
        ("42493", "-1", "invalid", "invalid"),
        ("37035:155376:", "", "invalid", "invalid"),
        ("v[0001-0002]", "v[0001-0003]", "invalid", "invalid"),
        ("42493", "53017", "solo", "held"),  # negative typical gain
        ("37089:155332:62834", "37082:155332:52976", "ordinary", "ordinary"),
        ("37089", "156000", "solo", "A"),  # slow estimate may exceed stay
        ("62834", "48000", "ordinary", "A"),  # positive and higher tier
    ],
)
def test_costs(controller, old, new, case, expected):
    cmd = [controller, case, PRICE.replace(old, new)]
    assert subprocess.check_output(cmd, text=True).strip() == expected
