import unittest

import numpy as np

from weldstudy.region_retrieval import five_neighbors, region_descriptor


class RegionRetrievalTest(unittest.TestCase):
    def test_native_overlap_at_a_tile_boundary(self):
        grid = np.eye(4).reshape(2, 2, 4)
        # Native x=24..40 maps to canvas x=14..22, so both columns contribute.
        geometry = (48, 56, 4, 2, 24, 28)
        actual = region_descriptor(grid, (24, 0, 40, 8), geometry)
        expected = np.array([2, 6, 0, 0]) / np.sqrt(40)
        np.testing.assert_allclose(actual, expected)

    def test_one_pixel_at_full_field_edge(self):
        grid = np.eye(4).reshape(2, 2, 4)
        np.testing.assert_array_equal(region_descriptor(grid, (31,31,32,32), (32,32,0,0,32,32)), grid[1,1])

    def test_group_constraint_and_tie_order(self):
        q = np.array([[1., 0.]])
        x = np.array([[1., 0.]] * 6)
        np.testing.assert_array_equal(five_neighbors(q, x), [[0, 1, 2, 3, 4]])
        np.testing.assert_array_equal(five_neighbors(q, x, np.array([8, 8, 2, 4, 1, 9])), [[0, 2, 3, 4, 5]])
