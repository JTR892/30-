import unittest

import numpy as np

from weldstudy.local_gradient import local_gradient_maps, masked_gradient_histogram


class LocalGradientTests(unittest.TestCase):
    def test_horizontal_and_vertical_ramps_occupy_expected_bins(self):
        rows, columns = np.indices((14, 18))
        mask = np.ones(rows.shape, dtype=bool)
        for ramp, expected_bin in ((columns, 0), (rows, 4), (-columns, 0), (-rows, 4)):
            with self.subTest(expected_bin=expected_bin, ramp=ramp[1, 1]):
                descriptor = masked_gradient_histogram(*local_gradient_maps(ramp), mask)
                self.assertEqual(descriptor.shape, (36,))
                self.assertAlmostEqual(np.linalg.norm(descriptor), 1)
                np.testing.assert_array_equal(np.flatnonzero(descriptor), expected_bin + 9 * np.arange(4))

    def test_additive_offset_and_positive_gain_preserve_descriptor(self):
        rows, columns = np.indices((14, 18))
        valid = 0.01 * (2 * rows + columns)
        mask = np.zeros(valid.shape, dtype=bool)
        mask[2:11, 3:10] = True
        before = masked_gradient_histogram(*local_gradient_maps(valid), mask)
        after = masked_gradient_histogram(*local_gradient_maps(0.4 + 0.5 * valid), mask)
        np.testing.assert_allclose(before, after, atol=1e-14, rtol=0)

    def test_relative_grid_and_mask_support(self):
        bins = np.zeros((7, 10), dtype=np.intp)
        weight = np.full(bins.shape, 100.0)
        mask = np.zeros(bins.shape, dtype=bool)
        for point, bin_number in (((2, 2), 1), ((2, 7), 2), ((4, 2), 3), ((4, 7), 4)):
            mask[point] = True
            bins[point] = bin_number
            weight[point] = 1.0
        descriptor = masked_gradient_histogram(bins, weight, mask)
        np.testing.assert_array_equal(np.flatnonzero(descriptor), [1, 11, 21, 31])
        np.testing.assert_array_equal(descriptor[[1, 11, 21, 31]], np.full(4, 0.5))

    def test_flat_valid_field_keeps_zero_descriptor(self):
        valid = np.full((5, 3), 0.4)
        mask = np.ones_like(valid, dtype=bool)
        descriptor = masked_gradient_histogram(*local_gradient_maps(valid), mask)
        np.testing.assert_array_equal(descriptor, np.zeros(36))


if __name__ == "__main__":
    unittest.main()
