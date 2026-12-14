import unittest

import numpy as np

from weldstudy.placement_evaluation import FAMILY, PRIMARY, TERMS, decisions
from weldstudy.seed_statistics import contrast, paired_draws


class PlacementChecks(unittest.TestCase):
    def test_interaction_pairs_the_same_streams(self):
        rng = np.random.default_rng(77)
        x = {k: rng.uniform(-.1, .1, size=(3, 32, 9)) for k in "ABDE"}
        _, values, groups = contrast(x, TERMS["I"], paired_draws())
        target = (x["D"]-x["E"]) - (x["B"]-x["A"])
        np.testing.assert_allclose(values, target[:, :, 0].mean(0), atol=1e-15)
        np.testing.assert_allclose(groups, target[:, :, 1:].mean((0, 1)), atol=1e-15)

    def test_direction_and_improvement_are_separate(self):
        self.assertEqual(len(set(FAMILY)), 10)
        def scores():
            return {k: dict(p_win=.0001, seed_lo=.002, group_lo=.001, mean=.03, wins=32)
                    for k in FAMILY}
        a, b = scores(), scores()
        shifts = {k: np.tile([-.075, 0., -.02, -.04], (32, 1)) for k in PRIMARY}
        self.assertTrue(all(decisions(a, b, shifts, shifts)[2].values()))
        b["I"]["p_win"] = .7
        shifts["C-B"][0:, 2] = -.08
        directions, practical, claims = decisions(a, b, shifts, shifts)
        self.assertTrue(directions["C-B"]["replicated"])
        self.assertFalse(practical["C-B"]["retention"])
        self.assertEqual(claims, {"C": False, "C_spatial": False, "D": True, "D_spatial": False})
        b["D-B"]["wins"] = 31
        self.assertFalse(decisions(a, b, shifts, shifts)[2]["D"])
