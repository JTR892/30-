from itertools import combinations, combinations_with_replacement
import unittest

import numpy as np

from scripts.score_receipt_holdout_pairs import ari_from_counts, summarize
from weldstudy.development_pairs import pair_hit_counts


class ReceiptHoldoutPairsTests(unittest.TestCase):
    def test_defect_indices_exclude_good_and_remove_self_pairs(self):
        labels = ["A", "good", "B", "A", "B", "B"]
        clusters = np.array([8, 8, 0, 8, 8, 0])
        indices = [np.flatnonzero(np.asarray(labels) == c) for c in ("A", "B")]
        hits = pair_hit_counts(clusters, indices, [(0, 0), (0, 1), (1, 1)], 9)
        self.assertEqual(hits, [1, 2, 1])
        rows = [dict(class_a=a, class_b=b, pairs_per_run=n)
                for (a, b), n in zip(combinations_with_replacement("AB", 2), [1, 6, 3])]
        # Of 10 pairs, the reference and prediction each co-cluster 4. Two are common.
        self.assertAlmostEqual(ari_from_counts(rows, hits), 1/6)

    def test_exact_ranks_and_ties_at_cutoff(self):
        # C-D and A-D have different denominators but tie for the third position.
        pairs = [dict(class_a=a, class_b=b, pairs_per_run=n)
                 for (a, b), n in zip(combinations("ABCD", 2), [10, 10, 10, 10, 10, 20])]
        hits = [8, 5, 4, 2, 0, 8]
        configs = [dict(model=arm, same_cluster_pairs=hits) for arm in ("baseline", "spatial")]
        result = summarize(pairs, configs, dict.fromkeys("ABCD", 5), [["A","B"], ["C","D"], ["B","C"]])
        self.assertEqual(result["recovered"], 2)
        self.assertTrue(result["boundary_tie"])
        self.assertEqual([r["rank_matched"] for r in pairs], [1, 2, 3, 5, 6, 3])
        self.assertEqual(pairs[5]["spatial_minus_baseline"], 0)

    def test_primary_rank_uses_common_support(self):
        pairs = [dict(class_a=a, class_b=b, pairs_per_run=10)
                 for a, b in combinations_with_replacement("ABC", 2)]
        hits = [10, 9, 5, 8, 7, 6]
        configs = [dict(model=arm, same_cluster_pairs=hits) for arm in ("baseline", "spatial")]
        result = summarize(pairs, configs, {"A": 5, "B": 1, "C": 6}, [["A", "C"]])
        self.assertEqual(result["matched_pairs"], 1)
        self.assertEqual((pairs[2]["rank_all"], pairs[2]["rank_matched"]), (3, 1))
        self.assertIsNone(pairs[1]["rank_matched"])
        self.assertIsNone(pairs[0]["rank_all"])


if __name__ == "__main__":
    unittest.main()
