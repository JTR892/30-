"""Hand-computable clustering and geometry counterexamples."""

import unittest

from weldstudy.evaluation import align_references, cluster_stability, clustering_metrics, representation_geometry


CLASSES = ("good", "a", "b", "absent")


class EvaluationTests(unittest.TestCase):
    def scores(self, labels, assignments):
        return clustering_metrics(labels, assignments, class_order=CLASSES, normal_class="good")

    def test_negative_ari_and_lexicographically_tied_mapping(self):
        scores = self.scores("aabb", [0, 1, 0, 1])
        self.assertEqual(scores["cluster_to_class"], ["a", "b", "good", "absent"])
        self.assertEqual(scores["overall"]["ari"], -0.5)
        self.assertEqual(scores["defect_subset"]["ari"], -0.5)
        self.assertEqual(scores["overall"]["macro_f1"], 0.5)
        self.assertEqual(self.scores("aabb", [3, 2, 3, 2])["overall"]["ari"], -0.5)
        self.assertEqual(self.scores("aabb", [3, 3, 0, 0])["overall"]["ari"], 1.0)

    def test_full_mapping_reused_with_no_hit_and_absent_classes(self):
        scores = self.scores(["good", "good", "good", "a", "b"], [0, 0, 0, 0, 1])
        self.assertEqual(scores["cluster_to_class"], ["good", "b", "a", "absent"])
        self.assertEqual(scores["overall"]["support"], [3, 1, 1, 0])
        self.assertEqual(scores["overall"]["f1"], [6 / 7, 0.0, 1.0, None])
        self.assertAlmostEqual(scores["overall"]["macro_f1"], 13 / 21)
        subset = scores["defect_subset"]
        self.assertEqual(subset["support"], [0, 1, 1, 0])
        self.assertEqual(subset["f1"], [None, 0.0, 1.0, None])
        self.assertEqual(subset["macro_f1"], 0.5)

    def test_single_reference_class_and_empty_defect_subset(self):
        scores = self.scores(["good", "good"], [2, 2])
        self.assertEqual(scores["overall"]["reference_class_count"], 1)
        self.assertIsNone(scores["overall"]["ari"])
        self.assertIsNone(scores["defect_subset"]["ari"])
        self.assertIsNone(scores["defect_subset"]["macro_f1"])

    def test_id_join_obeys_frozen_order_and_checks_coverage(self):
        reference = {"second": ("a", "y"), "first": ("good", "x")}
        self.assertEqual(align_references(["first", "second"], reference), (["good", "a"], ["x", "y"]))
        with self.assertRaises(ValueError):
            align_references(["first", "first"], reference)

    def test_geometry_skips_same_component_and_breaks_ties_by_frozen_order(self):
        result = representation_geometry([[1, 0], [0, 1], [-1, 0], [1, 0]], list("aabc"),
                                         ["group", "other", "third", "group"], class_order=tuple("abc"), k=1)
        self.assertEqual(result["within_by_class"], [2.0, None, None])
        self.assertAlmostEqual(result["between"], 7 / 3)
        self.assertAlmostEqual(result["between_over_within"], 7 / 6)
        self.assertEqual(result["knn_by_class"], [1.0, 0.0, 0.0])
        self.assertAlmostEqual(result["knn_purity"], 1 / 3)
        self.assertEqual(result["knn_neighbors_available"], [1] * 4)

    def test_geometry_zero_within_and_no_eligible_neighbors(self):
        result = representation_geometry([[1, 0], [1, 0], [0, 1]], list("aab"), ["same"] * 3,
                                         class_order=tuple("ab"))
        self.assertEqual(result["within"], 0.0)
        self.assertEqual(result["between"], 2.0)
        self.assertIsNone(result["between_over_within"])
        self.assertIsNone(result["knn_purity"])
        self.assertEqual(result["knn_neighbors_available"], [0] * 3)
        other = representation_geometry([[1, 0], [1, 0], [0, 1]], list("aab"), ["same", "same", "other"],
                                        class_order=tuple("ab"))
        self.assertEqual(other["knn_neighbors_available"], [1, 1, 2])

    def test_stability_by_seed_pair_uses_same_assignments_up_to_permutation(self):
        result = cluster_stability({2: [0, 0, 1, 1], 0: [1, 1, 0, 0], 1: [0, 1, 0, 1]})
        self.assertEqual(result, [{"seeds": [0, 1], "ari": -0.5}, {"seeds": [0, 2], "ari": 1.0},
                                  {"seeds": [1, 2], "ari": -0.5}])
