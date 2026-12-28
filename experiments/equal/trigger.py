"""Decide whether to volunteer a revision while a request is pending.

Only the choice of reporting event is varied. All arms share feasibility,
costs, withdrawals, authorization, post-delivery checks and training.
"""


def publish(policy, previous, current):
    if policy not in ("I", "E", "D"):
        raise ValueError(policy)
    if previous is None:
        return True
    if policy == "I":
        return False
    if policy == "E":
        return previous[1] != current[1]
    return previous != current
