import unittest

import numpy as np

from weldstudy.reference_evaluation import pair_rates, reference_difference, registered_checks


class ReferenceScoresTests(unittest.TestCase):
    def test_fixed_reference_is_not_an_extra_seed_axis(self):
        p = np.array([[[.04, .10, .09]], [[.02, .03, .08]]])
        same, draws = reference_difference(p, p)
        self.assertIsNone(same["seed17"])
        self.assertEqual(same["ties"], 2)
        np.testing.assert_array_equal(draws, [0, 0])
        b = p - np.array([.005, -.003, .01])[None, :, None]
        paired, draws = reference_difference(p, b)
        self.assertEqual(paired["positive"], 4)
        self.assertEqual(paired["negative"], 2)
        self.assertAlmostEqual(paired["mean"], .004)
        self.assertAlmostEqual(paired["seed42"], -.003)
        np.testing.assert_allclose(draws, [.004, .004])
        large, _ = reference_difference(p[:1, :, :1], b[:1, :, :1])
        self.assertIsNone(large["lo"])
        with self.assertRaises(ValueError):
            reference_difference(b, b)

    def test_pairs_do_not_cross_folds(self):
        counts = [[[2, 0], [1, 1], [0, 2]], [[0, 3], [0, 2], [2, 0]]]
        # Fold 1 has 2/4 cross pairs, fold 2 has 6/6. The third class
        # has no same-cluster pairs with the first class in either fold.
        np.testing.assert_allclose(pair_rates(counts, pore=0, incomplete=1), [.8, .5, 1, .4])

    def test_ari_alone_cannot_pass_joint_check(self):
        small = dict(mean=.021, lo=.0001)
        large = dict(mean=.025, seed17=.01, seed42=.02, seed101=.045)
        d = np.array([[-.08, -.02, .01, -.01]] * 3)
        self.assertTrue(registered_checks(small, large, d, d)["joint"])
        loss = d.copy()
        loss[:, 1] = -.10
        self.assertFalse(registered_checks(small, large, loss, d)["joint"])
        split = d.copy()
        split[0, 0] = 0
        self.assertFalse(registered_checks(small, large, d, split)["cross"])
        large["seed42"] = 0
        self.assertFalse(registered_checks(small, large, d, d)["ari"])
