import unittest

import numpy as np

from scripts.score_development_occlusion import VIEWS, dose_summary, score


class OcclusionScoreTests(unittest.TestCase):
    def test_changed_membership_and_coassignment_have_distinct_denominators(self):
        # The middle image occurs in both pairs yet counts once per configuration in the primary analysis.
        vectors = np.zeros((2, 3, 5, 2))
        vectors[:, :, :, 0] = 1
        vectors[0, 0, 1] = (0, 1)
        vectors[1, 0, 1] = (-1, 0)
        vectors[:, 2, 2] = (0, 1)
        clusters = np.zeros((2, 3, 5), dtype=int)
        clusters[:, 2] = 1
        clusters[0, 1, 1] = 1
        cases = [(1, 2, 3, "baseline"), (1, 2, 3, "spatial")]
        r = score(vectors, clusters, cases, ["x", "y", "z"], [(0, 1), (1, 2)], ["same", "apart"])
        self.assertAlmostEqual(r["primary"]["global"]["all"]["target_minus_neighbor"], 1/6)
        self.assertEqual(r["primary"]["global"]["all"]["image_signs"], {"positive": 1, "zero": 1, "negative": 1})
        self.assertEqual(r["primary"]["global"]["all"]["configuration_signs"], {"positive": 1, "zero": 1, "negative": 0})
        self.assertEqual(r["primary"]["local"]["all"]["target"], 0.)
        changes = r["fixed_center"]["global_target"]
        self.assertEqual(changes["image_configurations"], 6)
        self.assertEqual(changes["image_assignment_changes"], 1)
        self.assertEqual(changes["pair_transitions"], {"pair_configurations": 4, "intact_same": 2, "intact_apart": 2,
                                                     "masked_same": 2, "masked_apart": 2,
                                                     "same_to_apart": 1, "apart_to_same": 1})
        self.assertEqual(changes["pair_majority_after_by_intact_majority"]["same"]["tie"], 1)
        self.assertEqual(changes["pair_majority_after_by_intact_majority"]["apart"]["tie"], 1)
        self.assertAlmostEqual(r["gap"]["global_target"]["same_minus_apart"], -1.5)

    def test_tiny_cosine_drifts_retain_precision(self):
        vectors = np.zeros((1, 3, 5, 2))
        vectors[..., 0] = 2.
        vectors[0, 0, 1, 1] = 2.e-10
        clusters = np.zeros((1, 3, 5), dtype=int)
        clusters[:, 2] = 1
        r = score(vectors, clusters, [(1, 1, 1, "m")], ["x", "x", "x"], [(0, 1), (1, 2)], ["same", "apart"])
        self.assertGreater(r["primary"]["global"]["all"]["target_minus_neighbor"], 0.)
        self.assertAlmostEqual(r["primary"]["global"]["all"]["target_minus_neighbor"] / (1.e-20/6), 1.)

    def test_dose_averages_weight_unique_images_equally(self):
        doses = {
            "a": {v: {"area_pixels": 4, "changed_pixels": 2, "normalized_mad": 0.5} for v in VIEWS[1:]},
            "b": {v: {"area_pixels": 100, "changed_pixels": 100, "normalized_mad": 0.7} for v in VIEWS[1:]},
        }
        g = dose_summary(doses, ["a", "b"])["global_target"]
        self.assertEqual((g["selected_pixels"], g["changed_pixels"]), (104, 102))
        self.assertEqual(g["mean_image_fraction_changed"], 0.75)
        self.assertEqual(g["mean_normalized_mad"], 0.6)
