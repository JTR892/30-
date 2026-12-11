import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from weldstudy.mutual_graph import (
    assign_nearest_centroid,
    assign_neighbor_plurality,
    centroids_for_labels,
    fit_mutual_graph,
    mutual_neighbor_graph,
)


class MutualGraphTests(unittest.TestCase):
    def test_mutual_neighbors_resolve_ties_by_anchor_order(self):
        anchors = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
        expected = np.zeros((4, 4), dtype=bool)
        expected[0, 1] = expected[1, 0] = True
        np.testing.assert_array_equal(mutual_neighbor_graph(anchors, n_neighbors=1), expected)

    def test_spectral_fit_retains_two_disconnected_training_components(self):
        anchors = np.array([[1, 0], [-1, 0], [1, 0.1], [-1, 0.1], [1, -0.1], [-1, -0.1]])
        with threadpool_limits(limits=1):
            labels, topology = fit_mutual_graph(anchors, n_neighbors=2, n_clusters=2)
        self.assertEqual(topology, dict(edges=6, isolates=0, components=2, largest_component=3))
        np.testing.assert_array_equal(labels[::2], np.full(3, labels[0]))
        np.testing.assert_array_equal(labels[1::2], np.full(3, labels[1]))
        self.assertNotEqual(labels[0], labels[1])
        centers = centroids_for_labels(anchors, labels, n_clusters=2)
        np.testing.assert_array_equal(assign_nearest_centroid(anchors, centers), labels)

    def test_neighbor_vote_uses_nearest_voter_only_to_resolve_ties(self):
        labels = np.array([0, 1, 0, 1, 2, 2, 0])
        neighbors = np.array([[4, 3, 0, 1, 2], [0, 4, 1, 3, 5], [3, 4, 6, 0, 2]])
        np.testing.assert_array_equal(
            assign_neighbor_plurality(neighbors, labels, n_clusters=3), [1, 2, 0]
        )
