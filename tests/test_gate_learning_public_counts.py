"""Verify the training and diagnostic results without images, boxes, or model states."""

from pathlib import Path
import subprocess
import sys
import unittest


class GateLearningReportTests(unittest.TestCase):
    def test_reconstruct_paired_estimates_and_spatial_controls(self):
        script = Path(__file__).resolve().parents[1] / "scripts/verify_gate_learning.py"
        result = subprocess.check_output([sys.executable, "-I", str(script)], text=True)
        self.assertIn("Verified 512 cluster tables, 384 training traces", result)
        self.assertIn("896 spatial rows, and 96 summaries", result)
        self.assertIn("B-F direction across both development scopes: False", result)
