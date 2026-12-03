import unittest

from scripts.score_development_matched_dose import METHODS, matched_doses, paired_architectures


def dose_row(t, n, left, right):
    result = {}
    for method in METHODS:
        budget = min(t, n) if method == "full" else min(t, n)//2
        for site, capacity, canvas in (("target", t, left), ("neighbor", n, right)):
            result[method + "_" + site] = dict(area_pixels=11, capacity_l1=capacity, planned_l1=budget,
                                                native_l1=budget, canvas_mean_abs=canvas)
    return result


class MatchedDoseScoringTests(unittest.TestCase):
    def test_round_down_zero_and_canvas_imbalance_survive_native_matching(self):
        rows = {"a": dose_row(3, 4, 0.02, 0.00), "b": dose_row(1, 9, 0.00, 0.02),
                "c": dose_row(0, 8, 0.00, 0.00)}
        stats = matched_doses(rows)
        full, half = stats["full"], stats["half"]
        self.assertEqual((full["sum_native_l1_per_site"], half["sum_native_l1_per_site"]), (4, 1))
        self.assertEqual((full["zero_dose_images"], half["zero_dose_images"]), (1, 2))
        self.assertEqual(half["zero_paired_capacity_images"], 1)
        self.assertEqual(full["mean_paired_canvas_target_minus_neighbor"], 0.)
        self.assertAlmostEqual(full["mean_absolute_paired_canvas_difference"], 0.04/3)
        rows["a"]["half_target"]["native_l1"] += 1
        with self.assertRaisesRegex(ValueError, "budget"):
            matched_doses(rows)

    def test_architecture_difference_pairs_each_setting_and_preserves_ties(self):
        rows = []
        for arm, seed, x in (("spatial", 1, -0.3), ("baseline", 2, 0.1),
                             ("spatial", 2, 0.1), ("baseline", 1, -0.5)):
            rows.append(dict(arm=arm, updates=12, size=8, seed=seed,
                             full={"target_minus_neighbor":x}, half={"target_minus_neighbor":-x}))
        stats = paired_architectures(rows)
        self.assertAlmostEqual(stats["full"]["mean_spatial_minus_baseline"], 0.1)
        self.assertAlmostEqual(stats["half"]["mean_spatial_minus_baseline"], -0.1)
        self.assertEqual(stats["full"]["setting_signs"], {"positive":1, "negative":0, "zero":1})
        with self.assertRaisesRegex(ValueError, "both arms"):
            paired_architectures(rows[:-1])
