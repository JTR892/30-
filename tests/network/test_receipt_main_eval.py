from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts.evaluate_receipt_main import group_scores, score


class MainEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.plan = {"study_id": "synthetic", "updates": 8, "sizes": [4, 8, 16],
                     "repeats": [{"initialization_seed": 1}, {"initialization_seed": 2}],
                     "models": ["baseline", "spatial"], "k": 3, "device": "cpu"}
        self.labels = np.array(["good", "good", "A", "A", "B", "B"])
        self.assignments = {}
        for n, seed, arm, fit in product(self.plan["sizes"], (1, 2), self.plan["models"], ("common", "own")):
            self.assignments[n, seed, arm, fit] = np.array([0, 0, 1, 1, 2, 2]) if (
                arm == "spatial" and n == 16 and fit == "common" and seed == 2
            ) else np.array([0, 0, 1, 2, 1, 2])

    def test_primary_uses_large_common_defects_and_pairs_seeds_before_averaging(self):
        result = group_scores(self.plan, self.assignments, self.labels, "good")
        self.assertEqual(result["primary"]["baseline"], -0.5)
        self.assertEqual(result["primary"]["spatial"], 0.25)
        self.assertEqual(result["primary"]["delta"], 0.75)
        for row in result["size_interactions"]:
            if row["fit"] == "own":
                self.assertEqual(row["mean"], 0.)
            elif row["metric"] == "defect_ari":
                self.assertEqual([v["delta_large_minus_small"] for v in row["by_seed"]], [0., 1.5])
        self.assertEqual(len(result["cells"]), 24)

    def test_undefined_single_defect_class_and_all_image_analysis(self):
        result = group_scores(self.plan, self.assignments, np.where(self.labels == "B", "A", self.labels), "good")
        self.assertIsNone(result["primary"]["delta"])
        self.assertTrue(all(r["baseline"] is not None for r in result["cells"] if r["metric"] == "ari"))

    def test_incomplete_prediction_matrix_stops_before_reference_open(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("scripts.evaluate_receipt_main.read", return_value=self.plan), \
                 patch("scripts.evaluate_receipt_main.checked_allocation", return_value={}), \
                 patch("scripts.evaluate_receipt_main.verified_predictions", side_effect=ValueError("missing matrix")), \
                 patch("scripts.evaluate_receipt_main.sha256_file") as reference_hash:
                with self.assertRaisesRegex(ValueError, "missing matrix"):
                    score(root/"plan", root, root, root/"references", root/"allocation", root/"history", root/"result")
                reference_hash.assert_not_called()
