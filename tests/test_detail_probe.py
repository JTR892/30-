import unittest

import numpy as np

from weldstudy.detail_probe import (FINE, PARENT, changes, contrasts, fractions,
                                    parent_indices, rectangles, render)


class DetailProbeTests(unittest.TestCase):
    def test_edges_and_parents(self):
        for bounds in ((3, 1, 33, 45), (0, 7, 128, 177), (2, 1, 7, 9)):
            top, left, h, w = bounds
            s = rectangles(bounds, FINE)
            p = rectangles(bounds, PARENT)[parent_indices()]
            for r in (s, p):
                np.testing.assert_array_equal(r[:, 0] + r[::-1, 2], 2*top+h)
                np.testing.assert_array_equal(r[:, 1] + r[::-1, 3], 2*left+w)
                self.assertTrue(np.all(r[:, 2:] > r[:, :2]))
            self.assertTrue(np.all(s[:, :2] >= p[:, :2]))
            self.assertTrue(np.all(s[:, 2:] <= p[:, 2:]))
        np.testing.assert_array_equal(np.bincount(parent_indices()), 16)

    def test_quartet_and_no_change(self):
        image = np.random.default_rng(7).random((40, 60), dtype=np.float32)
        bounds = (1, 2, 32, 48)
        image[1:3, 2:4] = .25
        x = changes(image, bounds)
        stack = render(image, x['index'], x['values'])
        self.assertEqual(x['target'][0], 0.)
        np.testing.assert_array_equal(x['target'], x['target'][::-1])
        np.testing.assert_array_equal(stack[[0, 383, 384, 767]], np.stack([image]*4))
        np.testing.assert_array_equal(stack[:, 0], np.stack([image[0]]*768))
        actual = np.abs(stack.astype(float)-image).sum((1, 2)).reshape(2, 384)
        np.testing.assert_allclose(actual, x['dose'], rtol=0, atol=1e-12)
        self.assertTrue(np.all(abs(actual-x['target']) <= x['sizes']*2**-24 + 1e-10))
        v = image[1:3, 4:6].astype(float)
        z = stack[1, 1:3, 4:6]
        self.assertTrue(np.all(abs(z-np.median(v)) <= abs(v-np.median(v))+1e-7))

    def test_area_and_control(self):
        boxes = np.array([[0., 0., 1/24, 1/16], [0., 0., 1., 1.], [.12, .13, .22, .79]])
        mass = fractions(boxes)
        np.testing.assert_allclose(mass.sum(1), 1.)
        self.assertEqual(mass[0, 0], 1.)
        np.testing.assert_allclose(mass[1], 1/384)
        r = np.random.default_rng(31).normal(size=(3, 6, 384))
        own, ctrl = contrasts(r, boxes)
        for i, m in enumerate(mass):
            np.testing.assert_allclose(own[i], r[i] @ (m-m[::-1]), atol=1e-13)
            np.testing.assert_allclose(ctrl[i], np.delete(r, i, 0).mean(0) @ (m-m[::-1]), atol=1e-13)
