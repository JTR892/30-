"""Check the development contrasts using only the released numeric tables."""

from pathlib import Path
import subprocess
import sys
import unittest


class AttentionSeedsReportTests(unittest.TestCase):
    def test_reconstruct_streams_and_joint_decisions_from_public_counts(self):
        script = Path(__file__).resolve().parents[1] / "scripts/verify_attention_seeds_counts.py"
        output = subprocess.check_output([sys.executable, "-I", str(script)], text=True)
        self.assertIn("Verified 4096 ARIs and NMIs", output)
        self.assertIn("96 seed intervals, 48 group interpolations, 14 joint directions", output)
        self.assertIn("462 pair-rate rows and 768 trajectory summaries", output)
        self.assertIn("Reproduced directions", output)
