from itertools import combinations, product
import json
import unittest

import numpy as np

from weldstudy.development_pairs import development_pair_report


class DevelopmentPairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classes = list("ABCDEFGH")
        # H is absent and G is a singleton. Each other class has five rows.
        cls.labels = list("AAAAABBBBBCCCCCDDDDDEEEEEFFFFFG") + ["normal"] * 481
        cls.assignments = {}
        for u, n, seed, model, fit in product((128, 512), (512, 2048), (17, 42, 101),
                                              ("baseline", "spatial"), ("common", "own")):
            if fit == "own" or (u, n, seed, model) == (512, 2048, 101, "spatial"):
                vector = np.zeros(512, dtype=int)
            else:
                vector = np.arange(512) % 5
            cls.assignments[u, n, seed, model, fit] = vector
        cls.result = development_pair_report(cls.labels, cls.assignments, cls.classes, normal_label="normal")

    def test_every_per_run_fraction_matches_direct_enumeration(self):
        # Include the good rows in the callable, then enumerate only the named defect pairs.
        rows = self.result["per_run"]
        self.assertEqual(len(rows), 48 * 36)
        for row in rows:
            a, b = row["class_a"], row["class_b"]
            ix = [i for i, label in enumerate(self.labels) if label == a]
            jx = [i for i, label in enumerate(self.labels) if label == b]
            pairs = list(combinations(ix, 2) if a == b else product(ix, jx))
            key = tuple(row[k] for k in ("updates", "size", "seed", "model", "fit"))
            vector = self.assignments[key]
            count = sum(int(vector[i] == vector[j]) for i, j in pairs)
            self.assertEqual(row["same_cluster_pairs"], count)
            self.assertEqual(row["pairs_per_run"], len(pairs))
            self.assertEqual(row["rate"], count / len(pairs) if pairs else None)

    def test_common_rank_weighting_ties_and_low_support(self):
        cross = self.result["common_cross_ranking"]
        self.assertEqual(len(cross), 28)
        for row in cross:
            if row["pairs_per_run"]:
                self.assertEqual(row["rank"], 1)
                self.assertAlmostEqual(row["mean_rate"], (23 / 5 + 1) / 24)
            else:
                self.assertIsNone(row["rank"])
        supported = self.result["common_cross_ranking_min5"]
        self.assertEqual(len(supported), 15)
        self.assertTrue(all(row["supported_rank"] == 1 for row in supported))
        within = self.result["common_within"]
        self.assertEqual([r["mean_rate"] for r in within], [1 / 24] * 6 + [None, None])
        cell = next(r for r in self.result["cell_means"] if (r["updates"], r["size"], r["model"], r["fit"],
                    r["class_a"], r["class_b"]) == (512, 2048, "spatial", "common", "A", "B"))
        self.assertEqual(cell["runs"], 3)
        self.assertAlmostEqual(cell["mean_rate"], (1 + 2 / 5) / 3)
        json.dumps(self.result, allow_nan=False)

    def test_only_common_fit_determines_rank_and_zero_is_defined(self):
        indices = {name: i for i, name in enumerate(self.classes)}
        indices.update(B=0, D=0, normal=8)
        partition = np.array([indices[label] for label in self.labels])
        vectors = {k: partition if k[-1] == "common" else np.zeros_like(partition) for k in self.assignments}
        result = development_pair_report(self.labels, vectors, self.classes, normal_label="normal")
        ranking = result["common_cross_ranking"]
        self.assertEqual([(r["class_a"], r["class_b"]) for r in ranking[:3]],
                         [("A", "B"), ("A", "D"), ("B", "D")])
        self.assertEqual([r["rank"] for r in ranking[:4]], [1, 1, 1, 4])
        self.assertEqual(ranking[3]["mean_rate"], 0.0)
        self.assertIsNone(ranking[-1]["mean_rate"])
