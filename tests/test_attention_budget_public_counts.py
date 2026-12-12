"""Run the RC-DEV-BUDGET checks with only Python's standard library."""

from pathlib import Path
import subprocess
import sys
import unittest


class AttentionBudgetCountsTests(unittest.TestCase):
    def test_reconstruct_from_public_data(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "verify_attention_budget_counts.py"
        output = subprocess.check_output([sys.executable, "-I", "-S", str(script)], text=True)
        self.assertIn("Verified 288 ARIs and NMIs", output)
        self.assertIn("92 contrasts", output)
        self.assertIn("budget_signal", output)
