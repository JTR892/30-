import unittest

import numpy as np

from scripts.check_receipt_pixel_relations import full_matches, keys, orientations
from weldstudy.source_survey import exact_overlap


class TransformedReceiptTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(231).integers(100, 30000, size=(71, 113), dtype=np.uint16)

    def test_transposed_and_flipped_arrays_with_positive_gray_scaling(self):
        expected = keys(self.image)
        for orientation, rotated in orientations(self.image):
            with self.subTest(orientation=orientation):
                scaled = rotated * 2 + 19
                self.assertEqual(keys(scaled), expected)
                matches = full_matches(self.image, scaled)
                self.assertEqual(len(matches), 1)
                self.assertFalse(matches[0]["same_intensities"])

    def test_equal_samples_do_not_hide_different_full_pixels(self):
        changed = self.image.copy()
        changed[1, 1] += 1
        self.assertEqual(keys(changed), keys(self.image))
        self.assertEqual(full_matches(self.image, changed), [])

    def test_unsigned_extremes_and_flat_inputs(self):
        image = np.array([[0, 65535, 1], [32768, 42, 99]], np.uint16)
        self.assertEqual(full_matches(image, np.rot90(image)),
                         [{"orientation": "transpose_left_right", "same_intensities": True}])
        flat = np.zeros_like(image)
        self.assertIsNone(keys(flat))
        self.assertEqual(full_matches(flat, flat), [])

    def test_flipped_crop_has_an_exact_informative_overlap(self):
        hidden = self.image[:, 11:][:, ::-1]
        candidates = {name: exact_overlap(self.image, transformed)
                      for name, transformed in orientations(hidden)}
        self.assertIsNone(candidates["identity"])
        self.assertEqual(candidates["left_right"], (0, 11, self.image.shape[0] * (self.image.shape[1] - 11)))
