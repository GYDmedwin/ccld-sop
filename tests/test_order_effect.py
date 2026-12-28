"""The controller knows its input history, never the eventual training outcome."""

import pytest
from experiments.order_effect.verify import match
from experiments.revision.verify import compare


def test_ambiguous_prefix_and_tie():
    a = dict(ordinary=80, frozen=100, current=81, checkpoint=82, age_only=80)
    d = dict(a, current=79)
    assert match(dict(A=a, D=d)) == dict(
        A_first="A", D_first="D", frozen="A", age_only="D", checkpoint="A", current=None
    )
    with pytest.raises(AssertionError):
        match(dict(A=a))


def test_same_progress_has_one_age_origin():
    records = """SOP_ASYNC price job=3 request=r ms=100 step=128 left=232 redo=8 fast_us=45554 stay_us=157021 pause=3623 basis_ms=100
SOP_ASYNC price job=3 request=r ms=145 step=128 left=232 redo=0 fast_us=45554 stay_us=157021 pause=3623 basis_ms=100
SOP_ASYNC compare ms=260 move=3 ordinary=5 window=12000 work=102 ready=2 guard=1 gain=106"""
    (p,), _ = compare(records)
    assert (p["first_cp"], p["latest_cp"], p["frozen"], p["current"]) == (
        120,
        128,
        99,
        106,
    )
    with pytest.raises(AssertionError):
        compare(
            records.replace(
                "basis_ms=100\nSOP_ASYNC compare", "basis_ms=145\nSOP_ASYNC compare"
            )
        )
