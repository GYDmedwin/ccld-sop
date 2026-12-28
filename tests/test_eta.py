"""No calls to a live Slurm controller."""

import subprocess
import pytest
from tools.controller_fixture import compile_controller


@pytest.fixture(scope="module")
def controller(tmp_path_factory):
    return compile_controller(tmp_path_factory.mktemp("eta"), "eta")


@pytest.mark.parametrize(
    "case",
    [
        "history",
        "expired_history",
        "override",
        "review",
        "off",
        "unknown",
        "overdue",
        "fail",
        "drain",
        "restricted",
        "deadline",
        "hard",
    ],
)
def test_return_is_never_an_advance_grant(case, controller):
    actual = subprocess.check_output([controller, case], text=True).strip()
    assert actual == {"history": "move", "review": "move", "hard": "hard"}.get(
        case, "ordinary"
    )


def test_late_gain_uses_same_end_and_replays_progress():
    from experiments.eta.verify import delayed

    prefix = (
        "SOP_ASYNC price job=9 ms=1400 left=168 redo=0 "
        "fast_us=45000 stay_us=157000 pause=3600"
    )
    hist = {"boot_ms": 3100, "ordinary_us": 86000}
    assert delayed(prefix, 1400, 4000, hist, 108) == (22, 56)
    assert delayed(prefix, 1400, 1000, hist, 108) == (88, 91)
    assert delayed(prefix, 1400, 0, hist, 108) == (0, 0)


def test_late_review_and_bad_returns_are_not_future_information():
    from experiments.eta.verify import forecast

    prefix = """SOP_ASYNC return_clock node=v0010 event=start ms=500
SOP_ASYNC return_clock node=v0010 event=pass ms=4500
SOP_ASYNC state node=v0009 after=SUSPECT
SOP_ASYNC return_clock node=v0009 event=start ms=5000
"""
    assert forecast(prefix, 5000, "v0010") == (4000, "v0009", "history")
    reported = (
        prefix
        + """SOP_ASYNC state node=v0009 after=CHECKING
SOP_ASYNC review node=v0009 expected_ms=750 due_ms=5790
"""
    )
    assert forecast(reported, 5100, "v0010") == (690, "v0009", "review")
    assert forecast(reported, 6000, "v0010") == (0, "none", "none")
    failed = reported + "SOP_ASYNC state node=v0009 after=QUARANTINED\n"
    assert forecast(failed, 5300, "v0010") == (0, "none", "none")
