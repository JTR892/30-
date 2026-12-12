import unittest

import numpy as np

from weldstudy.spatial_controls import displace, field_areas, gate_readouts, region_readouts


class SpatialControlsTests(unittest.TestCase):
    def test_fitted_pixel_counts_include_partial_cells(self):
        areas = field_areas((3, 4), (1, 3, 4, 4), 2)
        np.testing.assert_array_equal(areas, [[0, 1, 2, 1], [0, 2, 4, 2], [0, 1, 2, 1]])

    def test_roll_odd_and_even_groups_retains_padding_and_singletons(self):
        areas = np.array([[0, 3, 4, 3], [4, 2, 3, 4], [4, 1, 4, 1]])
        weights = np.arange(12).reshape(3, 4)
        shifted, moved = displace(weights, areas)
        np.testing.assert_array_equal(shifted, [[0, 6, 8, 1], [10, 5, 3, 2], [4, 11, 7, 9]])
        self.assertEqual(moved, 10)
        self.assertEqual((areas * weights).sum(), (areas * shifted).sum())

    def test_constant_matches_bypass_and_movement_can_preserve_values(self):
        grid = np.eye(4, dtype=np.float32).reshape(2, 2, 4)
        weights = np.array([[1, 2], [1, 3]], dtype=np.float32) / 7
        vectors, counts = gate_readouts(grid, weights, (8, 8, 0, 0, 8, 8), stride=4)
        self.assertEqual(counts, (4, 4, 2))
        expected = np.array([[1, 2, 1, 3], [1, 1, 1, 1], [1, 3, 1, 2]])
        np.testing.assert_allclose(vectors, expected / np.linalg.norm(expected, axis=1)[:, None])
        np.testing.assert_allclose(vectors[1], 0.5, rtol=0, atol=1e-15)

    def test_padding_gets_no_weight_and_reflection_is_paired(self):
        grid = np.array([[[[5, 0], [0, 4], [10, 10]]]])
        areas = np.array([[[[2, 2, 0]], [[2, 0, 0]], [[0, 2, 0]]]])
        x, zero = region_readouts(grid, areas)
        np.testing.assert_allclose(x[0, 0], np.array([5, 4]) / np.sqrt(41))
        np.testing.assert_array_equal(x[0, 1:], np.eye(2))
        self.assertFalse(zero.any())
        grid[0, 0, 1] = 0
        x, zero = region_readouts(grid, areas)
        np.testing.assert_array_equal(zero, [[False, True]])
        np.testing.assert_array_equal(x[0, 2], x[0, 0])


if __name__ == "__main__":
    unittest.main()
