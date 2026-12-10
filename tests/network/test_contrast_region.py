import unittest

import numpy as np
from scipy.ndimage import label

from weldstudy.contrast_region import contrast_component, contrast_region_weights


class ContrastRegionTests(unittest.TestCase):
    def test_selects_one_contiguous_region_and_preserves_area(self):
        gray = np.zeros((96, 128), dtype=np.float32)
        gray[13:93, 18:118] = 1
        gray[31:37, 38:43] = 0
        valid = gray[13:93, 18:118]
        selected, fallback = contrast_component(valid)
        self.assertFalse(fallback)
        self.assertTrue(selected[20, 22])
        self.assertEqual(label(selected, np.ones((3, 3)))[1], 1)
        weights, coverage = contrast_region_weights(gray, (13, 18, 80, 100))
        self.assertEqual(weights.shape, (3, 6, 8))
        np.testing.assert_array_equal(weights.sum(axis=(1, 2)), (8000, selected.sum(), selected.sum()))
        self.assertEqual(coverage[1:3], (0, 0))
        self.assertFalse(coverage[3])

    def test_flat_valid_field_falls_back_to_whole_even_with_padding(self):
        gray = np.zeros((32, 48), dtype=np.float32)
        gray[8:21, 2:43] = 0.75
        weights, coverage = contrast_region_weights(gray, (8, 2, 13, 41))
        np.testing.assert_array_equal(weights[0], weights[1])
        np.testing.assert_array_equal(weights[0], weights[2])
        self.assertEqual(coverage, (1, 1, 1, True))
