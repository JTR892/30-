import csv
from math import comb
from pathlib import Path
import random
import unittest

import numpy as np

from weldstudy.seed_statistics import (
    DIRECTIONS, EXPLANATORY, MODEL_PAIRS, attribution, contrast, direction_checks,
    holm, paired_draws, practical_checks, upper_tail,
)


class SeedStatisticsTests(unittest.TestCase):
    def test_random_streams_locked_and_new(self):
        plan = Path(__file__).resolve().parents[1] / "config/attention_seeds.20261213.csv"
        with plan.open() as f:
            rows = [list(map(int, row)) for row in list(csv.reader(f))[1:]]
        self.assertEqual([r[0] for r in rows], list(range(1, 33)))
        self.assertEqual([v for row in rows for v in row[1:]],
                         random.Random(20261213).sample(range(100000, 2147483647), 96))
        self.assertEqual(len(DIRECTIONS), 14)
        self.assertEqual(len(MODEL_PAIRS), 7)
        self.assertEqual(len(EXPLANATORY), 10)

    def test_exact_tail_and_holm_ties(self):
        self.assertEqual(upper_tail(32), 2**-32)
        self.assertEqual(upper_tail(0), 1)
        self.assertEqual(upper_tail(28), sum(comb(32, k) for k in range(5)) / 2**32)
        self.assertEqual(holm(dict(b=.04, a=.01, c=.04, d=.8)),
                         dict(a=.04, b=.12, c=.12, d=.8))

    def test_interaction_averages_folds_before_counting_signs(self):
        v = np.zeros((3, 32, 3))
        weights = v.copy()
        weights[0, 0, :] = .9
        weights[1:, 0, :] = -.1
        weights[:, 1, :] = -.1
        weights[:, 2, :] = 1.e-14
        inputs = dict(Z128R=.1+weights, N128R=v+.04, Z512R=v+.22, N512R=v+.16)
        result, pairs, groups = contrast(inputs, DIRECTIONS["G128-G512"], paired_draws())
        self.assertEqual((result["wins"], result["losses"], result["ties"]), (1, 1, 30))
        self.assertAlmostEqual(pairs[0], .7/3)
        self.assertAlmostEqual(pairs[1], -.1)
        np.testing.assert_allclose(groups, pairs.mean())
        self.assertEqual(result["p_win"], 1-2**-32)
        large = {key: x[:1, :, :1] for key, x in inputs.items()}
        self.assertIsNone(contrast(large, DIRECTIONS["G128-G512"], paired_draws())[0]["group_lo"])

    def test_one_scope_and_otherwise_positive_recipe_controls(self):
        small = {k: dict(mean=.1, group_lo=.01, seed_lo=.03, p_win=.001) for k in DIRECTIONS}
        large = {k: {**v, "group_lo": None} for k, v in small.items()}
        small["Z4-C4"]["group_lo"] = -.01
        large["G128-GF"]["p_win"] = .51
        small["GL"]["seed_lo"] = -.01
        small["ZTR-Z128R"] = small["ZLR-Z128R"] = dict(mean=.04)
        large["ZTR-Z128R"] = large["ZLR-Z128R"] = dict(mean=-.01)
        directions = direction_checks(small, large)
        self.assertEqual(directions["G128-GF"]["p_joint"], .51)
        self.assertEqual(attribution(directions, small, large),
                         {"P0": True, "P1": False, "P2": False, "P3": False, "P4": False})

    def test_mean_improvement_does_not_override_retention_or_single_reversal(self):
        r = dict(mean=.025, wins=32)
        a = np.zeros((32, 4))
        b = np.tile([-.06, -.01, .04, -.02], (32, 1))
        self.assertTrue(practical_checks(r, r, a, b, True)["practical"])
        b[0, 0] = .01
        result = practical_checks(r, r, a, b, True)
        self.assertTrue(result["cross_large"])
        self.assertFalse(result["practical"])
        b[:, 0] = -.06
        b[:, 1] = -.08
        self.assertFalse(practical_checks(r, r, a, b, True)["practical"])
