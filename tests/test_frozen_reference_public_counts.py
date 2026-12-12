"""Validate the released RC-DEV-PRE evidence with no learning dependencies."""

from pathlib import Path
import subprocess
import sys
import unittest


class FrozenReferencePublicCountsTests(unittest.TestCase):
    def test_public_reconstruction_in_isolated_interpreter(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "verify_frozen_reference_counts.py"
        output = subprocess.check_output([sys.executable, "-I", "-S", str(script)], text=True)
        self.assertIn("Verified 264 ARIs and NMIs", output)
        self.assertIn("P1-B1", output)
        self.assertIn("P2-B2", output)
