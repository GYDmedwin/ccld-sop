"""Pure core tests: no CM, launcher or third-party dependency."""

import unittest
from ccld_sop.policy import Action, Evidence, Resources, decide


class TestPolicy(unittest.TestCase):
    def test_solver_lives_without_cm(self):
        self.assertEqual(decide(Evidence(("a", "b"), 5)).action, Action.CONTINUE)
        self.assertEqual(
            decide(Evidence(("a", "b"), 5, awaiting_progress=True)).action, Action.WAIT
        )
        self.assertEqual(decide(Evidence(("a", "b"), None)).action, Action.WAIT)

    def test_recompute_placement_not_rank_count(self):
        e = Evidence(("a", "a", "b", "b"), 12, True, 8)
        for spare in [("c",), ("b", "c", "c")]:
            r = Resources(frozenset(["b", "c"]), frozenset(["a"]), spare)
            p = decide(e, r)
            self.assertEqual(p.action, Action.REPLACE)
            self.assertEqual(p.target, ("c", "c", "b", "b"))
            self.assertEqual(p.from_step, 8)

    def test_old_host_must_be_rechecked(self):
        e = Evidence(("one",), 5, True, 2)
        self.assertEqual(decide(e).action, Action.WAIT)
        self.assertEqual(
            decide(e, Resources(frozenset(["one"]))).action, Action.RESTART
        )
        self.assertEqual(
            decide(e, Resources(frozenset(["extra"]), spares=("extra",))).action,
            Action.WAIT,
        )

    def test_cannot_reuse_previous_update(self):
        e = Evidence(("a",), 12, interrupted=True)
        self.assertEqual(
            decide(e, Resources(frozenset(["a"]))).reason, "no_recovery_point"
        )

    def test_not_enough_nodes_or_unreliable_inventory(self):
        e = Evidence(("a", "b"), 15, True, 10)
        for r in [
            Resources(frozenset(["c", "d"]), frozenset(["a", "b"]), ("c", "c")),
            Resources(frozenset(["a", "b", "c"]), frozenset(["a"]), ("c",)),
            Resources(frozenset(["b", "c"]), frozenset(["a"]), ("b",)),
        ]:
            self.assertEqual(decide(e, r).action, Action.WAIT)
