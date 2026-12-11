import unittest

import numpy as np
from scipy.ndimage import label

from weldstudy.multiscale_region import equal_area_regions, grow_connected


class MultiscaleRegionTests(unittest.TestCase):
    def test_priority_growth_and_row_first_ties(self):
        score = np.array([[2, 2, 6], [2, 9, 2], [2, 2, 7]])
        chosen = grow_connected(score, 4)
        np.testing.assert_array_equal(
            chosen, [[True, False, True], [False, True, False], [False, False, True]]
        )

    def test_equal_area_connectivity_and_reflection(self):
        image = np.zeros((63, 86), dtype=float)
        rr, cc = np.indices(image.shape)
        image = np.exp(-((rr - 22) ** 2 + (cc - 26) ** 2) / 80)
        image += 0.6 * np.exp(-((rr - 41) ** 2 + (cc - 63) ** 2) / 16)
        masks = equal_area_regions(image)
        self.assertGreater(masks[0].sum(), 0)
        self.assertLess(masks[0].sum(), image.size)
        self.assertEqual({int(mask.sum()) for mask in masks}, {int(masks[-1].sum())})
        self.assertTrue(all(label(mask, np.ones((3, 3)))[1] == 1 for mask in masks))
        np.testing.assert_array_equal(masks[2], masks[1][::-1, ::-1])

    def test_flat_image_returns_full_field(self):
        self.assertTrue(all(mask.all() for mask in equal_area_regions(np.zeros((25, 31)))))


if __name__ == "__main__":
    unittest.main()
