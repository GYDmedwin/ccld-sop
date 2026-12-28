"""Shared case names for the CPU harness and its dependency-free verifier."""

CASES = (
    "clean",
    "inquiry",
    "crash",
    "lost",
    "review",
    "unusable",
    "exhausted",
    "expired",
    "ack_lost",
    "ack_missing",
)
DECLINED = {"exhausted": "deadline", "expired": "lease_expired"}
