"""Native tier ordering, without changes to the exposed quote or health API."""

from subprocess import check_output

import pytest

from tools.controller_fixture import compile_controller


@pytest.fixture(scope="module")
def controller(tmp_path_factory):
    return compile_controller(tmp_path_factory.mktemp("tier"), "priority")


@pytest.mark.parametrize(
    "case,grants",
    [
        ("normal", "3"),  # a later high-tier held request beats both alternatives
        ("mismatch", "1"),  # partition cannot run on this node
        ("earliest", "2"),  # two equally urgent held jobs
        ("short", "3"),  # ETA decides equal-tier ties
        ("long", "1"),
        ("two", "31"),  # dispatch all surplus without reversing priority
        ("parents", "4"),  # higher tier even with lower short-horizon gain
        ("refresh", "1"),  # use current Slurm records at dispatch
        ("binding", "2"),  # a higher tier cannot steal a named grant
        ("hard", "4"),  # uninterrupted protection of minimum replacement needs
        ("guard", ""),
        ("drain", ""),
    ],
)
def test_priority(controller, case, grants):
    assert check_output([controller, case], text=True).strip() == grants
