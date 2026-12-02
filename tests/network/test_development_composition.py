from hashlib import sha256
from itertools import product
import unittest

import numpy as np
from sklearn.metrics import adjusted_rand_score

from weldstudy.development_composition import BUDGETS, FITS, MODELS, NORMAL_COUNTS, SEEDS, SIZES
from weldstudy.development_composition import analyze_composition, nested_rows


class DevelopmentCompositionTests(unittest.TestCase):
    def setUp(self):
        self.ids = [f"mock_{i:04}" for i in range(512)]
        self.labels = np.array((["pore", "crack", "notch"] * 52) + ["good"] * 356)
        self.cluster_labels = np.unique(self.labels, return_inverse=True)[1]
        self.uniform = np.zeros(512, dtype=int)
        keys = product(BUDGETS, SIZES, SEEDS, MODELS, FITS)
        self.assignments = {k: self.uniform for k in keys}

    def test_nested_all_defects_and_rank_order_independent_of_input_order(self):
        rows = nested_rows(self.ids, self.labels, "good", 7)
        self.assertEqual(len(rows[0]), 156)
        ranked_ids = sorted(self.ids[156:], key=lambda sid: sha256(f"2026120305:7:{sid}".encode()).hexdigest())
        reverse = nested_rows(self.ids[::-1], self.labels[::-1], "good", 7)
        for count in NORMAL_COUNTS:
            selected = {self.ids[i] for i in rows[count]}
            self.assertEqual(selected, set(self.ids[:156]) | set(ranked_ids[:count]))
            self.assertEqual(selected, {self.ids[::-1][i] for i in reverse[count]})
            self.assertTrue(np.all(np.diff(rows[count]) > 0))
        self.assertFalse(np.array_equal(rows[184], nested_rows(self.ids, self.labels, "good", 9)[184]))

    def test_all_arms_share_rows_and_signed_contrasts_average_within_draw(self):
        # The two perfect cells at seed 17 have opposite scale ordering at short vs long budget.
        for u, n in ((128, 512), (512, 2048)):
            self.assignments[u, n, 17, "spatial", "common"] = self.cluster_labels
        noisy = self.cluster_labels.copy()
        noisy[::4] = np.arange(len(noisy[::4])) % 3
        self.assignments[512, 512, 101, "spatial", "own"] = noisy
        report = analyze_composition(self.ids, self.labels, self.assignments, normal_label="good")
        self.assertEqual(len(report["replicates"]), 32 * 5 * 3 * 2 * 4)
        self.assertEqual(len(report["replicate_contrasts"]), 32 * 5 * 3 * 2)
        for row in report["contrast_means"]:
            if row["fit"] == "common":
                self.assertAlmostEqual(row["small_minus_large_short"], 1/3)
                self.assertAlmostEqual(row["small_minus_large_long"], -1/3)
                self.assertAlmostEqual(row["change_in_small_minus_large"], -2/3)
                self.assertEqual(row["change_in_small_minus_large_negative"], 32)
                self.assertEqual(row["small_short_minus_large_long_equal_exposure"], 0.)
            if row["normal_count"] in (0, 356):
                self.assertEqual(row["change_in_small_minus_large_min"], row["change_in_small_minus_large_max"])
        for row in report["replicate_mean_contrasts"]:
            if row["normal_count"] == 184 and row["fit"] == "own":
                ix = nested_rows(self.ids, self.labels, "good", row["rep"])[184]
                expected = adjusted_rand_score(self.labels[ix], noisy[ix]) / 3
                self.assertAlmostEqual(row["change_in_small_minus_large"], expected)
        shifts = report["shift_184_minus_356"]
        self.assertEqual(len(shifts["seed_draws"]), 32 * 3 * 2)
        self.assertEqual(len(shifts["draw_means"]), 32 * 2)
        for row in shifts["draw_means"]:
            if row["fit"] == "common":
                self.assertEqual(row["interaction_shift"], 0.)
            else:
                ix = nested_rows(self.ids, self.labels, "good", row["rep"])[184]
                change = adjusted_rand_score(self.labels[ix], noisy[ix]) - adjusted_rand_score(self.labels, noisy)
                self.assertAlmostEqual(row["interaction_shift"], change / 3)
        del self.assignments[128, 512, 42, "baseline", "own"]
        with self.assertRaises(ValueError):
            analyze_composition(self.ids, self.labels, self.assignments, normal_label="good")
