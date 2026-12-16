"""Regression tests for weighted split-conformal quantile math (issue #6)."""
import math
import unittest

from conformal_gate import conformal_quantile, weighted_conformal_quantile


class WeightedQuantileTests(unittest.TestCase):
    def test_equal_weights_match_existing_rank_exactly(self):
        for n in range(1, 101):
            scores = [i / n for i in reversed(range(n))]
            for alpha in (0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.9):
                for weight in (0.125, 1, 7, 1e300):
                    with self.subTest(n=n, alpha=alpha, weight=weight):
                        self.assertEqual(
                            weighted_conformal_quantile(scores, [weight] * n, alpha, weight),
                            conformal_quantile(scores, alpha),
                        )

    def test_weighted_order_and_test_mass(self):
        scores = [0.8, 0.2, 0.5]
        weights = [2, 6, 1]
        self.assertEqual(weighted_conformal_quantile(scores, weights, 0.5, 1), 0.2)
        self.assertEqual(weighted_conformal_quantile(scores, weights, 0.25, 1), 0.8)
        self.assertTrue(math.isinf(weighted_conformal_quantile(scores, weights, 0.1, 9)))

    def test_zero_weights_and_ties(self):
        self.assertEqual(
            weighted_conformal_quantile([0.1, 0.4, 0.4, 0.9], [0, 2, 2, 0], 0.5, 1),
            0.4,
        )

    def test_scale_invariance_and_large_finite_weights(self):
        for scale in (2.0 ** -900, 1, 2.0 ** 900):
            self.assertEqual(
                weighted_conformal_quantile([0.2, 0.8], [6 * scale, 2 * scale], 0.5, scale),
                0.2,
            )
        self.assertEqual(
            weighted_conformal_quantile([0.2, 0.8], [1e308, 1e308], 0.5, 1e308), 0.8
        )

    def test_invalid_inputs(self):
        for weights in ([], [1, 2], [0], [-1], [math.inf], [math.nan], [True], ["1"]):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                weighted_conformal_quantile([0.2], weights, 0.1, 1)
        for test_weight in (0, -1, math.inf, math.nan, True, "1"):
            with self.subTest(test_weight=test_weight), self.assertRaises(ValueError):
                weighted_conformal_quantile([0.2], [1], 0.1, test_weight)
        for alpha in (0, 1, math.nan):
            with self.assertRaises(ValueError):
                weighted_conformal_quantile([0.2], [1], alpha, 1)
        for score in (math.nan, math.inf, -0.1, 1.1):
            with self.assertRaises(ValueError):
                weighted_conformal_quantile([score], [1], 0.1, 1)
