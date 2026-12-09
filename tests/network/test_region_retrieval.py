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


class WindowMatchingTest(unittest.TestCase):
    def test_context_stays_on_each_side_and_uses_the_same_pixels_at_the_border(self):
        from weldstudy.region_retrieval import paired_context_windows

        side_by_side = paired_context_windows((7, 1, 12, 13), (2, 1, 7, 13), (15, 20))
        self.assertEqual(side_by_side, ((7, 0, 12, 15), (2, 0, 7, 15)))
        stacked = paired_context_windows((1, 6, 13, 9), (1, 9, 13, 12), (15, 15))
        self.assertEqual(stacked, ((0, 6, 15, 9), (0, 9, 15, 12)))
        single = paired_context_windows((0, 1, 1, 2), (0, 0, 1, 1), (2, 2))
        self.assertEqual(single, ((0, 1, 1, 2), (0, 0, 1, 1)))

    def test_box_matching_is_scale_invariant_and_ties_follow_anchor_order(self):
        from weldstudy.region_retrieval import box_geometry, geometry_matched_anchors

        anchor = box_geometry([(5, 4, 15, 8), (10, 8, 30, 16), (1, 0, 3, 8)],
                              [(10, 20), (20, 40), (10, 20)])
        query = box_geometry([(15, 12, 45, 24)], [(30, 60)])
        np.testing.assert_array_equal(geometry_matched_anchors(query, anchor, 2), [[0, 1]])
