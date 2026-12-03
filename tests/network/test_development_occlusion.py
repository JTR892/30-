from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from scripts.run_development_occlusion import compare_and_assign, make_views, predict


class OcclusionTests(unittest.TestCase):
    def test_equal_native_masks_distinct_fills_and_tie_rounding(self):
        data = np.array([[1, 2, 120, 121], [8, 8, 151, 153]], dtype=np.uint16)
        original = data.copy()
        fields, dose = make_views(data, [0, 0, 2, 1], [2, 0, 4, 1])
        np.testing.assert_array_equal(data, original)
        np.testing.assert_array_equal(fields["global_target"][0], [64, 64, 120, 121])
        np.testing.assert_array_equal(fields["local_neighbor"][0], [1, 2, 120, 120])
        np.testing.assert_array_equal(fields["local_target"][0], [2, 2, 120, 121])
        self.assertEqual(dose["local_neighbor"]["changed_pixels"], 1)
        self.assertAlmostEqual(dose["local_target"]["normalized_mad"], 0.5 / 65535)
        for field in fields.values():
            np.testing.assert_array_equal(field[1], original[1])

    def test_overlapping_different_size_and_outside_windows(self):
        data = np.zeros((6, 8), dtype=np.uint16)
        for neighbor in ([1, 0, 3, 2], [2, 0, 4, 3], [-1, 2, 1, 4]):
            with self.assertRaises(ValueError):
                make_views(data, [0, 0, 2, 2], neighbor)

    def test_original_center_order_controls_tie(self):
        centers = np.array([[1,1], [-1,1], *[[9,9]]*7])
        np.testing.assert_array_equal(predict([[0, 0], [-0.2,1]], centers), [0, 1])

    def test_align_intact_predictions_to_original_ids(self):
        centers = np.array([[1.0, 0.0], [0.0, 1.0], *[[2.0, 2.0]] * 7])
        keys = [("a", "whole"), ("a", "global_target"), ("b", "whole")]
        vectors = centers[[0, 1, 1]]
        with TemporaryDirectory() as temp:
            previous = Path(temp) / "features.npz"
            common = Path(temp) / "common.npz"
            np.savez(previous, sample_ids=["b", "a", "a"], views=["whole", "roi", "whole"],
                     features=vectors[[2, 1, 0]])
            for expected in ([1, 0], [0, 1]):
                np.savez(common, sample_ids=["b", "a"], assignments=expected, centers=centers)
                if expected == [1, 0]:
                    pred, error, count = compare_and_assign(vectors, keys, previous, common)
                    np.testing.assert_array_equal(pred, [0, 1, 1])
                    self.assertEqual((0.0, 2), (error, count))
                else:
                    with self.assertRaisesRegex(ValueError, "assignments"):
                        compare_and_assign(vectors, keys, previous, common)
