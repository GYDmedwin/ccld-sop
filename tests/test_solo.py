"""Uncontested dispatch checks against the compiled controller."""

import subprocess

import pytest

from tools.controller_fixture import compile_controller


@pytest.fixture(scope="module")
def controller(tmp_path_factory):
    return compile_controller(tmp_path_factory.mktemp("solo"), "../tests/solo")


@pytest.mark.parametrize(
    "case,expected",
    [
        ("immediate", "moved"),
        ("timely", "moved"),
        ("late", "held"),
        ("replay", "held"),
        ("guard", "held"),
        ("two", "held"),
        ("urgent", "urgent"),
        ("ordinary", "ordinary"),
        ("expired", "expired"),
        ("lease", "expired"),
    ],
)
def test_long_handoff(controller, case, expected):
    assert subprocess.check_output([controller, case], text=True).strip() == expected
