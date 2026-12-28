"""Numerical checks run without CM or third-party packages."""

import unittest
from ccld_sop.benefit import Rates, compare, estimate


class BenefitTest(unittest.TestCase):
    rates = Rates(125, 100, 100)

    def test_normalise_across_baselines(self):
        pred = estimate(100, [(100, 80), (200, 180), (300, 300)])
        self.assertEqual((pred.typical, pred.low, pred.observations), (90, 80, 3))
        self.assertIsNone(estimate(100, []))

    def test_equal_finish_is_not_a_gain(self):
        x = compare(self.rates, 10000, 0, 20, 0, estimate(125, [(10, 10)]))
        self.assertEqual((x.stay_s, x.switch_s, x.required_tps), (100, 100, 125))
        self.assertFalse(x.worthwhile)

    def test_no_promise_still_outputs_price_of_switch(self):
        x = compare(self.rates, 10000, 5, 10, 200, None)
        self.assertEqual(x.required_tps, 120)
        self.assertIsNone(x.switch_s)
        self.assertFalse(x.worthwhile)

    def test_overlap_depends_on_checkpoint(self):
        pred = estimate(125, [(1, 1)])
        fresh = compare(self.rates, 10000, 10, 15, 0, pred, fresh=True)
        old = compare(self.rates, 10000, 10, 15, 0, pred)
        self.assertEqual((fresh.switch_s, old.switch_s), (97, 105))
        self.assertTrue(fresh.worthwhile)
        self.assertFalse(old.worthwhile)
        older = compare(self.rates, 10000, 10, 15, 250, pred)
        self.assertEqual(older.switch_s, 107)

    def test_stay_wins_before_spare_or_during_pause(self):
        for wait in (85, 100, 200):
            x = compare(self.rates, 10000, wait, 15, 0, estimate(125, [(1, 1)]))
            self.assertIsNone(x.required_tps)
            self.assertFalse(x.worthwhile)

    def test_positive_typical_gain_can_be_fragile(self):
        for r, pairs in [
            (Rates(125, 100, 120), [(1, 1)]),
            (self.rates, [(1, 1), (1, 1), (1, 0.8)]),
            (self.rates, [(1, 1), (1, 1), (1, 0)]),
        ]:
            x = compare(r, 10000, 0, 10, 0, estimate(125, pairs))
            self.assertGreater(x.saved_s, 0)
            self.assertFalse(x.worthwhile)

    def test_invalid_inputs(self):
        for value in [float("nan"), float("inf"), True, -2, "60"]:
            with self.assertRaises(ValueError):
                compare(self.rates, 1000, value, 20, 0, None)
            with self.assertRaises(ValueError):
                estimate(125, [(100, value)])
        with self.assertRaises(ValueError):
            estimate(125, [(0, 1)])


class PauseTest(unittest.TestCase):
    def test_adjust_recent_launch_keep_slow_restart(self):
        from ccld_sop.benefit import estimate_pause

        pause = estimate_pause(20, [(60, 40), (42, 20)])
        self.assertEqual((pause.typical, pause.slow), (41, 60))
        slower = estimate_pause(50, [(60, 40), (42, 20)])
        self.assertEqual((slower.typical, slower.slow), (71, 72))

    def test_missing_and_invalid_data(self):
        from ccld_sop.benefit import estimate_pause

        self.assertIsNone(estimate_pause(20, []))
        for init, pairs in [(None, [(60, 40), (42, 20)]), (10, [(60, None), (42, 20)])]:
            pause = estimate_pause(init, pairs)
            self.assertEqual(
                (pause.typical, pause.slow, pause.method), (51, 60, "history")
            )
        for pair in [(True, 0), (2, 3), (1, float("nan")), (-1, 0)]:
            with self.assertRaises(ValueError):
                estimate_pause(10, [pair])

    def test_slow_handover_can_reverse_a_nominal_gain(self):
        rates = Rates(200, 100, 100)
        result = compare(
            rates, 10000, 0, 41, 0, estimate(200, [(1, 1)]), slow_pause_s=60
        )
        self.assertEqual((result.saved_s, result.conservative_saved_s), (9, -10))
        self.assertFalse(result.worthwhile)
