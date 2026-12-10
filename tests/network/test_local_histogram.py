import unittest

import numpy as np

from weldstudy.local_histogram import prototype_histograms, tiled_descriptors


class LocalHistogramTests(unittest.TestCase):
    def test_tiling_uses_row_major_order(self):
        grid = np.eye(4).reshape(2, 2, 4)
        tiles = tiled_descriptors(grid, (32, 32, 0, 0, 32, 32), divisions=2)
        np.testing.assert_array_equal(tiles, np.eye(4))

    def test_tiling_weights_fractional_edges_and_excludes_padding(self):
        grid = np.array([[[1., 0.], [0., 1.]]])
        # Valid x range [9,24) splits at 16.5, half a pixel into the second cell.
        tiles = tiled_descriptors(grid, (16, 15, 0, 9, 16, 15), divisions=2)
        expected_left = np.array([7., .5]) / np.linalg.norm([7., .5])
        np.testing.assert_allclose(tiles, [expected_left, [0, 1], expected_left, [0, 1]])

    def test_zero_tiles_remain_zero(self):
        np.testing.assert_array_equal(
            tiled_descriptors(np.zeros((1, 1, 2)), (4, 4, 0, 0, 4, 4)),
            np.zeros((16, 2)),
        )

    def test_histogram_counts_tiles_independently_of_order(self):
        centers = np.array([[1., 0.], [0., 1.], [-1., 0.]])
        tiles = centers[[[1, 1, 0, 2], [2, 1, 0, 1]]]
        expected = np.repeat([[1., 2., 1.]], repeats=2, axis=0) / np.sqrt(6)
        np.testing.assert_allclose(prototype_histograms(tiles, centers), expected)
