import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from weldstudy.spatial_centers import assign_queries, fit_anchors


class SpatialCentersTests(unittest.TestCase):
    def test_identical_repeats_give_eight_anchor_centers(self):
        anchors = np.repeat(np.eye(8), 3, axis=0)
        with threadpool_limits(limits=1):
            c, ids = fit_anchors(anchors)
        self.assertEqual(c.shape, (8, 8))
        np.testing.assert_allclose(c[ids], anchors, atol=1e-14)

    def test_distinct_metrics_and_one_neighbor_per_group(self):
        q = np.array([[1., 0.]])
        centers = np.array([[0.25, 0.], [0.91, 0.31]])
        anchors = np.array([[1., 0.], [0.96, 0.28], [0.8, 0.6], [0.6, 0.8],
                            [0., 1.], [-0.6, 0.8]])
        for line, expected in [("A", 0), ("B", 1)]:
            pred, ranks = assign_queries(q, centers, anchors, [0, 0, 1, 2, 3, 4], line=line)
            self.assertEqual(pred.item(), expected)
            np.testing.assert_array_equal(ranks, [[0, 2, 3, 4, 5]])
