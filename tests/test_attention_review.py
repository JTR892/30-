import itertools
import math
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from weldstudy.attention_review import (
    angular_sum, batch_companions, changed_pairs, replaced_neighbors,
)


class AttentionReviewTests(unittest.TestCase):
    def test_paired_unit_vectors(self):
        left = np.array([[1., 0.]] * 4)
        right = np.array([[1., 0.], [0., 1.], [-1., 0.], [.5, math.sqrt(.75)]])
        self.assertAlmostEqual(angular_sum(left, right), 0 + 90 + 180 + 60)

    def test_neighbor_set_changes_ignore_rank(self):
        a = np.array([[0, 2, 3], [1, 5, 2]])
        b = np.array([[3, 0, 2], [3, 2, 4]])
        self.assertEqual(replaced_neighbors(a, b), 2)
        self.assertEqual(replaced_neighbors(b, a), 2)

    def test_permutation_invariance_and_toy_partitions(self):
        a = np.array([0, 0, 1, 2, 2])
        self.assertEqual(changed_pairs(a, 5 - a), 0)
        for partition in itertools.product(range(3), repeat=len(a)):
            direct = sum((a[i] == a[j]) != (partition[i] == partition[j])
                         for i, j in itertools.combinations(range(len(a)), 2))
            self.assertEqual(changed_pairs(a, np.array(partition)), direct)

    def test_same_order_and_cycle_boundary(self):
        self.assertEqual(batch_companions(6, 4, 3), [2] * 6)
        self.assertEqual(batch_companions(5, 3, 3), [4, 3, 3, 4, 2])


class PublishedReviewTests(unittest.TestCase):
    def test_pair_directions_match_direct_enumeration(self):
        from scripts.verify_attention_review import pair_directions

        truth = np.array([0, 1, 0, 1, 1])
        before = np.array([0, 1, 2, 1, 0])

        def table(groups):
            counts = np.zeros((2, 3), dtype=int)
            np.add.at(counts, (truth, groups), 1)
            return counts.tolist()

        for labels in itertools.product(range(3), repeat=len(before)):
            after = np.array(labels)
            gained = lost = 0
            for i, j in itertools.combinations(range(len(truth)), 2):
                old, new = before[i] == before[j], after[i] == after[j]
                if old != new:
                    if new == (truth[i] == truth[j]):
                        gained += 1
                    else:
                        lost += 1
            self.assertEqual(pair_directions(table(before), table(after), gained + lost),
                             (gained, lost))

    def test_declared_effects_from_development_counts(self):
        script = Path(__file__).resolve().parents[1] / "scripts/verify_attention_review.py"
        log = subprocess.check_output([sys.executable, "-I", str(script)], text=True)
        self.assertIn("Verified 1,792 cells, 512 shared cells, 256 trained gate endpoints", log)
        self.assertIn("1,024 readout summaries and 40 review rows", log)
