import unittest
from itertools import combinations
import numpy as np

from scripts.boundary_archives import transition, move


class FrozenGeometryTests(unittest.TestCase):
    def test_relabeling_changes_nothing(self):
        y = np.array([0, 0, 1, 1, 0, 0])
        a = np.array([0, 2, 1, 1, 1, 0])
        b = np.array([2, 1, 0])[a]
        result = transition(y, a, b, 3)
        self.assertEqual(result["changed_pairs"], 0)
        self.assertEqual(result["min_unmatched"], 0)

    def test_transitions_against_unordered_pairs(self):
        rng = np.random.default_rng(641)
        for _ in range(25):
            y, a, b = rng.integers(0, 5, (3, 33))
            result = transition(y, a, b, 5)
            counts = dict.fromkeys(("same_split", "same_rejoined", "diff_repaired", "diff_merged"), 0)
            for i, j in combinations(range(33), 2):
                before, after = a[i] == a[j], b[i] == b[j]
                if before != after:
                    if y[i] == y[j]:
                        counts["same_split" if before else "same_rejoined"] += 1
                    else:
                        counts["diff_repaired" if before else "diff_merged"] += 1
            for name, value in counts.items():
                self.assertEqual(result[name], value)

    def test_direction_and_all_rivals(self):
        centers = np.array([[0., 0.], [2., 0.], [0., 3.]])
        origin = np.zeros((3, 2))
        # Too short. Long enough in a safe direction. Crosses a non-runner-up plane.
        dest = np.array([[.2, 0.], [-1.2, 0.], [0., 1.7]])
        answer = move(origin, dest, centers, np.zeros(3, int))
        self.assertEqual((answer["short"], answer["missed_direction"], answer["crossed"]), (1, 1, 1))
        self.assertEqual(answer["changed_pairs"], 2)

    def test_closest_boundary_is_not_always_runner_up(self):
        # At (0.9, 0), center (0, .65) ranks second. The x=1.05 plane is closer than y=.325.
        centers = np.array([[0., 0.], [0., .65], [2.1, 0.]])
        x = np.array([[.9, 0.], [.9, 0.]])
        z = np.array([[1.1, 0.], [.7, 0.]])
        result = move(x, z, centers, np.zeros(2, int))
        self.assertAlmostEqual(result["radius_mean"], .15)
        self.assertEqual(result["crossed"], 1)
