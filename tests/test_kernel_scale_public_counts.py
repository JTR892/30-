"""Check the development contrasts using only the released numeric tables."""

from pathlib import Path
import subprocess
import sys
import unittest


class KernelScaleReportTests(unittest.TestCase):
    def test_reconstruct_streams_and_joint_decisions_from_public_counts(self):
        script = Path(__file__).resolve().parents[1] / "scripts/verify_kernel_scale_counts.py"
        output = subprocess.check_output([sys.executable, "-I", str(script)], text=True)
        self.assertIn("Verified 3584 ARIs and NMIs", output)
        self.assertIn("112 seed intervals, 56 group interpolations, 14 joint directions", output)
        self.assertIn("396 pair-rate rows, 512 previous cells, 256 reused snapshots and 128 new trajectories", output)
        self.assertIn("Reproduced directions", output)
