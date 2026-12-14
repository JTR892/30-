import unittest

import numpy as np

from weldstudy.gray_windows import greater_probability, local_gray, regions, stretch, whole_field, window
from weldstudy.objective_comparison import FAMILY, PRIMARY, TERMS, decisions, pair_ranking


class WindowTests(unittest.TestCase):
    def test_nearest_rank_and_tails(self):
        for n in (10, 100, 101, 200, 257):
            a = np.arange(n, dtype=np.uint16)[None] + 100
            old = a.copy()
            lo, hi = window(a)
            self.assertEqual((lo, hi), tuple(np.quantile(a, [.01, .99], method="inverted_cdf")))
            x = stretch(a, (lo, hi))
            self.assertEqual(x.dtype, np.float32)
            self.assertEqual((x.min(), x.max()), (0, 1))
            self.assertEqual(whole_field(a)["above"], n//100)
            np.testing.assert_array_equal(a, old)

    def test_collapsed_and_saturated(self):
        a = np.full((20, 20), 52, np.uint16)
        a[0, 0] = 65535
        self.assertEqual(whole_field(a)["changed"], 0)
        self.assertEqual(window(a), (52, 52))
        self.assertEqual(whole_field(a)["flat"], 1)
        self.assertIsNone(local_gray(a, [(8, 8, 12, 12)])["window_ratio"])

    def test_outward_union_and_partial_ring(self):
        a, b = regions((5, 8), [(0., 0., 2.5, 2.5), (1., 1., 4., 4.)])
        self.assertFalse((a & b).any())
        self.assertEqual(a.sum(), 14)
        self.assertEqual((a | b).sum(), 5*6)
        self.assertEqual(local_gray(np.ones((2, 3), np.uint16), [(0, 0, 3, 2)])["context_n"], 0)

    def test_contrast_and_standardized_difference(self):
        x = np.arange(400, dtype=np.uint16).reshape(20, 20)+1000
        stats = local_gray(x, [(6., 5., 11., 10.)])
        self.assertFalse(stats["clipped"])
        self.assertAlmostEqual(stats["raw_ratio"], stats["window_ratio"])
        self.assertGreater(stats["window_absolute"], stats["raw_absolute"])

    def test_ranks_and_ties(self):
        self.assertEqual(greater_probability([1, 2], [1, 2]), .5)
        self.assertEqual(greater_probability([2, 3], [1, 2]), .875)
        y, a = np.array([3, 5]), np.eye(2)
        self.assertEqual(pair_ranking(a, a, y, y, 3, 5), (1., 1.))
        self.assertEqual(pair_ranking(a[::-1], a, y, y, 3, 5), (0., 0.))
        self.assertEqual(pair_ranking(a*0+1, a, y, y, 3, 5), (.5, .5))

    def test_paired_signs(self):
        values = dict(G1=2, G2=3, F1=3, F2=4, F3=6, F4=9)
        delta = lambda k: sum((-1)**i * values[m] for i, m in enumerate(TERMS[k]))
        self.assertEqual(delta("J"), 0)
        self.assertEqual(delta("I"), 2)

    def test_direction_separate_from_retention(self):
        signs = {k: dict(mean=.04, group_lo=.02, seed_lo=.01, p_win=2**-32, wins=32)
                 for k in FAMILY}
        rates = {k: np.tile([-.07, 0, 0, -.01], (32, 1)) for k in PRIMARY}
        self.assertTrue(all(decisions(signs, signs, rates, rates)[2].values()))
        rates["F4-F2"][:, 1] = -.08
        dirs, passes, claims = decisions(signs, signs, rates, rates)
        self.assertTrue(dirs["F4-F2"]["replicated"])
        self.assertFalse(passes["F4-F2"]["practical"])
        self.assertFalse(claims["combination"])
        self.assertTrue(claims["window"])
