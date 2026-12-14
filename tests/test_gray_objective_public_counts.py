"""The aggregate evidence must be verifiable without training pixels or labels."""

from pathlib import Path
import subprocess
import sys
import unittest


class GrayObjectiveReportTests(unittest.TestCase):
    def test_reconstruct_gray_and_objective_comparisons(self):
        script = Path(__file__).resolve().parents[1] / "scripts/verify_gray_objective.py"
        output = subprocess.check_output([sys.executable, "-I", str(script)], text=True)
        self.assertIn("Rebuilt 1,280 cluster tables, including 512 earlier readouts", output)
        self.assertIn("Training-scope IP and PO counts (168, 612)", output)
        self.assertIn("'threefold': 460", output)
        self.assertIn("'expanded': 80660", output)
        self.assertIn("Seven practical tests, three joint decisions", output)
        self.assertIn("32,768 new updates, 712,000 vectors", output)
