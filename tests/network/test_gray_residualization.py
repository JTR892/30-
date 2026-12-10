import unittest

import numpy as np

from weldstudy.gray_residualization import fit_gray_direction, remove_gray_association


class GrayResidualizationTests(unittest.TestCase):
    def test_single_train_direction_applies_to_new_mean_values(self):
        training = np.array([[1., 1.], [2., 1.], [3., 1.]])
        center, slope = fit_gray_direction(training, np.array([.1, .2, .3]))
        self.assertAlmostEqual(center, .2)
        np.testing.assert_allclose(slope, [10, 0])
        holdout = remove_gray_association(np.array([[4., 1.]]), np.array([.4]), center, slope)
        np.testing.assert_allclose(holdout, np.array([[2., 1.]]) / np.sqrt(5))

    def test_constant_training_mean_removes_no_direction(self):
        data = np.eye(3)
        values = np.zeros(3)
        center, slope = fit_gray_direction(data, values)
        np.testing.assert_array_equal(slope, np.zeros(3))
        np.testing.assert_array_equal(remove_gray_association(data, values, center, slope), data)
