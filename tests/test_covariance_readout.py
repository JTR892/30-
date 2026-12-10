import unittest

import numpy as np

from weldstudy.covariance_readout import apply_covariance_readout, fit_covariance_readout


class CovarianceReadoutTest(unittest.TestCase):
    def test_zero_power_and_rank_deficient_input(self):
        anchors = np.array([[1., 0, 0], [-1., 0, 0], [1., 0, 0], [-1., 0, 0]])
        queries = np.array([[1, 1, 0], [1, 0, -1.]]) / np.sqrt(2)
        for p in (0., 0.125, 0.25):
            mean, matrix = fit_covariance_readout(anchors, p)
            np.testing.assert_array_equal(mean, [0., 0, 0])
            expected = np.diag(np.array([2., 0.5, 0.5]) ** (-p))
            np.testing.assert_allclose(matrix, expected, atol=1e-12)
            mapped = queries @ expected
            mapped /= np.linalg.norm(mapped, axis=1, keepdims=True)
            np.testing.assert_allclose(apply_covariance_readout(queries, mean, matrix), mapped, atol=1e-12)
            if p == 0:
                np.testing.assert_allclose(mapped, queries)

    def test_restore_mean_before_normalizing(self):
        anchors = np.array([[1., 0], [0., 1], [1., 0]])
        mean, matrix = fit_covariance_readout(anchors, 0.125)
        mapped = apply_covariance_readout(mean[None], mean, matrix)
        np.testing.assert_allclose(mapped[0], mean / np.linalg.norm(mean))
