import unittest

import numpy as np

from scripts.score_receipt_holdout import checked_assignments, score_matrix


class HoldoutScoringTests(unittest.TestCase):
    def test_each_fit_uses_its_own_frozen_centers_and_first_on_tie(self):
        features = np.array([[0.5], [1.]])
        centers = np.array([[0.], [1.]])
        checked_assignments(features, centers, np.array([0, 1]), 2)
        with self.assertRaises(AssertionError):
            checked_assignments(features, centers, np.array([1, 1]), 2)
        with self.assertRaises(AssertionError):
            checked_assignments(features, centers[::-1], np.array([0, 1]), 2)

    def test_single_defect_category_is_undefined_and_keeps_both_fits(self):
        plan = {"sizes": [2, 4], "updates": [1, 2], "seeds": [17, 42, 101], "fits": ["common", "own"],
                "models": ["baseline", "spatial"], "primary_fit": "common"}
        refs = np.array(["good", "good", "pore", "pore"])
        predicted = {}
        for n in plan["sizes"]:
            for u in plan["updates"]:
                for seed in plan["seeds"]:
                    for fit in plan["fits"]:
                        baseline = np.array([0, 1, 0, 1])
                        same_as_reference = (n, u) in ((2, 1), (4, 2))
                        predicted[u, n, seed, "baseline", fit] = baseline
                        predicted[u, n, seed, "spatial", fit] = np.array([1, 1, 0, 0]) if same_as_reference else baseline
        result = score_matrix(plan, predicted, refs, "good")
        self.assertTrue(all(result["development_order_repeated_on_common_all"].values()))
        self.assertEqual(result["ari_values_independently_recomputed"], 48)
        self.assertEqual(len(result["cells"]), 48)
        for row in result["contrast_means"]:
            expected = None if row["metric"] == "defect_ari" else -3.
            self.assertEqual(row["change_in_small_minus_large"], expected)
            if row["metric"] == "ari":
                self.assertEqual(row["small_short_minus_large_long_equal_exposure"], 0.)
