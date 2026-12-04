import json
import unittest
from fractions import Fraction

from scripts.verify_receipt_main_counts import ROOT, pair_score, verify


class ReceiptMainPublicCountsTests(unittest.TestCase):
    def test_negative_score_and_no_reference_variation(self):
        # Two balanced groups of two items, with each predicted pair crossing reference groups.
        counts = dict(total_pairs=6, reference_pairs=2, cluster_pairs=2, joint_pairs=0)
        self.assertEqual(pair_score(counts, [2, 2]), Fraction(-1, 2))
        self.assertIsNone(pair_score({**counts, "reference_pairs": 6, "joint_pairs": 2}, [4]))

    def test_archived_recovery_and_changed_seed_count(self):
        def read(path):
            return json.loads((ROOT / path).read_text(encoding="utf-8"))
        counts = read("docs/receipt_main_pair_totals_20261204.json")
        report = read("docs/receipt_main_results_20261204.json")
        plan = read("config/receipt_main.v1.json")
        result = verify(plan, counts, report)
        self.assertEqual((result["reconstructed_aris"], result["numeric_comparisons"]), (72, 160))
        counts["rows"][0]["joint_pairs"] += 1
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify(plan, counts, report)
