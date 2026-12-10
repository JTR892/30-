import unittest

import numpy as np

from weldstudy.features import cluster_representative_indices


class ClusterRepresentativeTests(unittest.TestCase):
    def test_single_and_double_representatives_preserve_anchor_tie_order(self):
        features = np.array([[0.], [40.], [10.], [2.], [12.]])
        labels = np.array([3, 7, 3, 3, 3])

        one = cluster_representative_indices(features, labels, per_cluster=1)
        two = cluster_representative_indices(features, labels, per_cluster=2)

        np.testing.assert_array_equal(one, [1, 2])
        np.testing.assert_array_equal(two, [0, 1, 2])

    def test_double_representatives_fall_back_for_identical_features(self):
        chosen = cluster_representative_indices(np.ones((3, 2)), np.array([1, 1, 1]), per_cluster=2)
        np.testing.assert_array_equal(chosen, [0])

    def test_two_members_are_an_exact_tie_despite_float_rounding(self):
        chosen = cluster_representative_indices(np.array([[0.1], [0.2]]), np.array([0, 0]), per_cluster=1)
        np.testing.assert_array_equal(chosen, [0])
