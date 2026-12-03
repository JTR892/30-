import unittest

import numpy as np

from scripts.run_development_matched_dose import allocate, make_views
from weldstudy.augment import RadiographViews


class MatchedDoseTests(unittest.TestCase):
    def test_equal_remainders_follow_raster_order_even_on_a_strided_rect(self):
        capacity = np.full((2, 4), 2, dtype=np.int64)[:, ::2]
        np.testing.assert_array_equal(allocate(capacity, 8, 3), [[1, 1], [1, 0]])

    def test_exact_product_when_int64_multiplication_overflows(self):
        capacity = np.array([2**35, 2**35 + 1], dtype=np.int64)
        actual = allocate(capacity, 2**36 + 1, 2**35)
        np.testing.assert_array_equal(actual, [2**34, 2**34])

    def test_partial_adjustment_toward_median_never_wraps_uint16(self):
        data = np.array([[0, 65535, 5, 8, 12]], dtype=np.uint16)
        fields, doses = make_views(data, [0, 0, 2, 1], [2, 0, 4, 1],
                                   RadiographViews((2, 5), 0, 0))
        np.testing.assert_array_equal(fields["full_target"], [[2, 65534, 5, 8, 12]])
        self.assertEqual(doses["full_target"]["fill_value"], 32768)
        self.assertEqual(doses["full_target"]["native_l1"], 3)
        self.assertEqual(doses["full_neighbor"]["native_l1"], 3)

    def test_odd_full_budget_and_zero_capacity(self):
        transform = RadiographViews((6, 9), 0, 0)
        data = np.array([[1, 4, 20, 30, 500], [200, 300, 400, 500, 600]], dtype=np.uint16)
        intact = data.copy()
        target, neighbor = [0, 0, 2, 1], [2, 0, 4, 1]
        fields, dose = make_views(data, target, neighbor, transform)
        np.testing.assert_array_equal(fields['full_target'][0], [2, 2, 20, 30, 500])
        np.testing.assert_array_equal(fields['full_neighbor'][0], [1, 4, 22, 29, 500])
        self.assertEqual(dose['half_target']['planned_l1'], 1)
        for level, total in [('full', 3), ('half', 1)]:
            for site in ['target', 'neighbor']:
                view = level + '_' + site
                self.assertEqual(dose[view]['native_l1'], total)
                self.assertGreater(dose[view]['canvas_mean_abs'], 0)
                np.testing.assert_array_equal(fields[view][1], intact[1])
        np.testing.assert_array_equal(data, intact)
        data[0, :2] = 2
        fields, dose = make_views(data, target, neighbor, transform)
        for name, field in fields.items():
            np.testing.assert_array_equal(field, data)
            if name != 'whole':
                self.assertEqual(dose[name]['changed_pixels'], 0)
                self.assertEqual(dose[name]['canvas_mean_abs'], 0)
