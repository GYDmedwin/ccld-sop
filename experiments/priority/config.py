"""Paired service tiers on two unchanged, continuous ETA Stream traces."""

ORDERS = {
    1: ("pIA1", "pCA1", "lCT1", "lIT1"),
    2: ("pCD2", "pID2", "lIA2", "lCA2"),
    3: ("pIT3", "pCT3", "lCD3", "lID3"),
}


def partition(arm, key):
    # All active parents and expansion donors stay on the same partition.
    if arm[2] == "A":
        return "standard"
    if arm[2] == "D" and key == "d":
        return "urgent"
    return "emulated"


def inputs(name, start, arm):
    from experiments.eta_stream.config import inputs as stream

    assert arm in sum(ORDERS.values(), ())
    return stream(name, start, arm[0] + "F1")
