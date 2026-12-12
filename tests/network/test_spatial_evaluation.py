import unittest

import numpy as np
from sklearn.metrics import adjusted_rand_score

from weldstudy.spatial_evaluation import ari_series, contrast_name, group_draws, paired_summary


class PairedSpatialTests(unittest.TestCase):
    def test_bootstrap_repeats_groups_and_keeps_original_cluster_numbers(self):
        labels = np.array([1, 2, 3, 3, 3, 1, 1])
        pred = np.array([6, 6, 4, 3, 4, 6, 0])
        membership, draws = group_draws([0, 1, 0, 0, 2, 2, 2], np.random.default_rng(17), 30)
        for keep in [labels > 0, labels != 2]:
            ari, matrix = ari_series(labels, pred, membership, draws, keep)
            self.assertEqual(matrix.sum(), keep.sum())
            for row, score in zip(draws, ari):
                indices = np.repeat(np.arange(len(labels)), row[membership] * keep)
                self.assertAlmostEqual(score, adjusted_rand_score(labels[indices], pred[indices]))

    def test_interaction_sign_and_no_interval_for_one_group(self):
        data = {f"B{k}": np.full((1, 3, 1), k * k / 100) for k in [1, 2, 4, 5]}
        terms = ("B5", "B4", "B1", "B2")
        self.assertEqual(contrast_name(terms), "(B5-B4)-(B2-B1)")
        result = paired_summary(data, terms)
        self.assertAlmostEqual(result["mean"], 0.06)
        self.assertEqual(result["positive"], 3)
        self.assertIsNone(result["lo"])

    def test_paired_draws_averaged_before_percentiles(self):
        a = np.array([[[0.1, -0.5, 0.5]] * 3, [[-0.1, 0.5, -0.5]] * 3])
        result = paired_summary({"A1": a, "A2": np.zeros_like(a)}, ("A1", "A2"))
        self.assertEqual((result["lo"], result["hi"]), (0, 0))
