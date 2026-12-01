import unittest

import numpy as np

from scripts.check_gray_order_relations import full_gray_matches, histogram_key


class GrayOrderRelationTests(unittest.TestCase):
    def setUp(self):
        self.ranks = np.array([[0, 1, 2, 3], [1, 2, 2, 0], [4, 1, 0, 3]], dtype=np.uint16)
        self.pixels = self.ranks * 7 + 300

    def test_nonlinear_maps_in_both_directions(self):
        for levels, order in [([0, 9, 99, 15023, 65535], "increasing"),
                              ([65535, 1500, 87, 7, 0], "decreasing")]:
            with self.subTest(order=order):
                mapped = np.array(levels, dtype=np.uint16)[np.rot90(self.ranks)]
                self.assertEqual(histogram_key(self.pixels), histogram_key(mapped))
                self.assertEqual(full_gray_matches(self.pixels, mapped),
                                 [{"orientation": "transpose_left_right", "order": order, "gray_map": "nonlinear"}])

    def test_negative_affine_map_keeps_equal_intensity_positions(self):
        matches = full_gray_matches(self.pixels, 65535 - self.pixels)
        self.assertEqual(matches, [{"orientation": "identity", "order": "decreasing", "gray_map": "affine"}])

    def test_histogram_equality_alone_cannot_confirm_relation(self):
        permuted = self.pixels.copy()
        permuted[0, 0], permuted[0, 2] = permuted[0, 2], permuted[0, 0]
        self.assertEqual(histogram_key(self.pixels), histogram_key(permuted))
        self.assertEqual(full_gray_matches(self.pixels, permuted), [])

    def test_constant_and_merged_levels(self):
        flat = np.zeros_like(self.pixels)
        self.assertIsNone(histogram_key(flat))
        self.assertEqual(full_gray_matches(flat, flat), [])
        self.assertEqual(full_gray_matches(self.pixels, self.ranks // 2), [])

    def test_all_uint16_levels(self):
        image = np.arange(65536, dtype=np.uint16).reshape(128, 512)
        matches = full_gray_matches(image, 65535 - image)
        self.assertIn({"orientation": "identity", "order": "decreasing", "gray_map": "affine"}, matches)
