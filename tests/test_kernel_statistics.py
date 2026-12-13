import unittest

import numpy as np

from weldstudy.kernel_statistics import (
    DIRECTIONS, EXPLANATORY, MODEL_PAIRS, attribution, direction_checks,
)
from weldstudy.seed_statistics import contrast, paired_draws


class KernelStatisticsTests(unittest.TestCase):
    def test_prespecified_effects(self):
        self.assertEqual(len(DIRECTIONS), 14)
        self.assertEqual(len(EXPLANATORY), 14)
        self.assertEqual(len(MODEL_PAIRS), 6)
        self.assertEqual(DIRECTIONS["CB128"], ("C128", "B128"))
        self.assertEqual(DIRECTIONS["CX128"], ("C128", "X128"))
        self.assertEqual(DIRECTIONS["CY256"], ("C256", "Y256"))
        # 0.1 at the matched resolution minus 0.3 at double resolution.
        scores = {k: np.full((3, 32, 2), v) for k, v in
                  zip(("C128", "B128", "C256", "B256"), (.3, .2, .35, .05))}
        summary, _, _ = contrast(scores, EXPLANATORY["CB128-CB256"], paired_draws())
        self.assertAlmostEqual(summary["mean"], -.2)

    def test_both_scopes_and_bounds_are_required(self):
        small = {k: dict(p_win=.0001, mean=.02, seed_lo=.005, group_lo=.003)
                 for k in DIRECTIONS}
        large = {k: dict(p_win=.0001, mean=.03, seed_lo=.004) for k in DIRECTIONS}
        large["CA128"]["p_win"] = .07
        small["CB128"]["group_lo"] = 0.
        large["CY128"]["seed_lo"] = -.01
        d = direction_checks(small, large)
        self.assertFalse(d["CA128"]["replicated"])
        self.assertFalse(d["CB128"]["replicated"])
        self.assertFalse(d["CY128"]["replicated"])
        self.assertTrue(d["CX128"]["replicated"])
        self.assertAlmostEqual(d["CX128"]["p_holm"], .0014)

    def test_high_resolution_and_arrangement_cannot_rescue_primary_contrast(self):
        d = {k: dict(replicated=True) for k in DIRECTIONS}
        p = {k: dict(practical=True) for k in MODEL_PAIRS}
        d["CB128"]["replicated"] = False
        p["CB128"]["practical"] = False
        a = attribution(d, p)
        self.assertTrue(a["models256"])
        self.assertTrue(a["arrangement_C128"])
        self.assertFalse(a["models128"])
        self.assertFalse(a["adopt_C"])
        p["CB128"]["practical"] = True
        d["CB128"]["replicated"] = True
        d["CX128"]["replicated"] = False
        a = attribution(d, p)
        self.assertFalse(a["arrangement_C128"])
        self.assertTrue(a["adopt_C"])
