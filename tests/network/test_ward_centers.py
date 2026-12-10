import unittest

import numpy as np

from weldstudy.features import fit_ward_centers


class WardCentersTests(unittest.TestCase):
    def test_centers_follow_first_training_occurrence(self):
        training = np.array([[10., 0.], [0., 2.], [12., 0.], [0., 3.]])
        labels, centers = fit_ward_centers(training, k=2)

        np.testing.assert_array_equal(labels, [0, 1, 0, 1])
        np.testing.assert_array_equal(centers, [[11., 0.], [0., 2.5]])
