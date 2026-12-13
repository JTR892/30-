"""Geometry is evaluated only once the image-only outputs are frozen."""
import unittest
import numpy as np

from weldstudy.gate_probe import attenuations, fractions, own_and_position, rotate, windows


class FrameChecks(unittest.TestCase):
    def test_opposite_windows_match_under_rotation_and_padding_is_untouched(self):
        rng = np.random.default_rng(15)
        for h, w in [(128, 192), (51, 192), (128, 61), (3, 5)]:
            y, x = (128-h)//2, (192-w)//2
            rect = (y, x, h, w)
            field = np.s_[y:y+h, x:x+w]
            raw = np.zeros((128, 192), np.float32)
            raw[field] = rng.random((h, w))
            original = raw.copy()
            out, dose = attenuations(raw, rect)
            cuts = windows(rect)
            np.testing.assert_array_equal(raw, original)
            np.testing.assert_allclose(dose, dose[::-1], atol=5e-5, rtol=0)
            np.testing.assert_allclose(dose, np.abs(out.astype(float)-raw).sum((1, 2)), atol=1e-10)
            for k, region in enumerate(cuts):
                mask = np.zeros_like(raw, dtype=bool)
                mask[region] = True
                self.assertEqual(mask.sum(), mask[field].sum())
                np.testing.assert_array_equal(out[k][~mask], raw[~mask])
                other = np.zeros_like(mask)
                other[cuts[23-k]] = True
                np.testing.assert_array_equal(other[field], mask[field][::-1, ::-1])
                self.assertLessEqual(out[k][region].max(), raw[region].max())
                self.assertGreaterEqual(out[k][region].min(), raw[region].min())

    def test_zero_dose_is_retained(self):
        x = np.ones((128, 192), np.float32) * .3
        x[0, 0] = .9
        values, dose = attenuations(x, (0, 0, 128, 192))
        self.assertTrue((values == x).all())
        self.assertTrue((dose == 0).all())

    def test_continuous_fraction_on_both_frames(self):
        box = np.array([[0., 0., .1, .1], [0, 0, 1, 1], [.4, .4, .6, .6]])
        valid = fractions(box)
        np.testing.assert_allclose(valid.sum(axis=1), 1.)
        self.assertEqual(valid[0, 0], 1)
        np.testing.assert_allclose(valid[1], 1/24)
        np.testing.assert_allclose(valid, fractions(rotate(box))[:, ::-1], atol=1e-14)
        padded = fractions(box, [32, 0, 64, 192])
        self.assertEqual(padded[0, 6], 1)
        np.testing.assert_allclose(padded[:, :6], 0)
        np.testing.assert_allclose(padded.sum(axis=1), 1)
        np.testing.assert_allclose(rotate(rotate(box)), box, atol=1e-15)

    def test_other_images_use_their_own_geometry_and_exclude_self(self):
        boxes = np.array([[.22, .10, .51, .81], [.15, .2, .65, .61], [0, 0, .2, .1]])
        masks = np.random.default_rng(17).random((3, 5, 24))
        bounds = np.array([[3, 0, 122, 192], [0, 33, 128, 126], [3, 0, 122, 192]])
        for frame in (bounds, None):
            own, other = own_and_position(masks, boxes, frame)
            for i, box in enumerate(boxes):
                ref = []
                for j in range(3):
                    where = None if frame is None else bounds[j]
                    diff = fractions(box, where) - fractions(rotate(box), where)
                    ref.append(masks[j] @ diff)
                np.testing.assert_allclose(own[i], ref[i], atol=1e-14)
                np.testing.assert_allclose(other[i], np.delete(ref, i, axis=0).mean(0), atol=1e-14)

    def test_invariant_position_map_has_no_image_specific_difference(self):
        boxes = np.array([[.7, .05, .95, .16], [.20, .4, .32, .74]])
        maps = np.tile(np.arange(24, dtype=float), (2, 5, 1))
        own, expected = own_and_position(maps, boxes)
        self.assertGreater(np.abs(own).max(), 0)
        np.testing.assert_allclose(own, expected, atol=1e-12)
