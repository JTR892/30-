import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class PilotIsolationTests(unittest.TestCase):
    def test_actual_opens_follow_synthetic_scope(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "isolation"
            subprocess.run([sys.executable, "scripts/verify_pilot_isolation.py", "--out", str(out)],
                           cwd=root, check=True, timeout=90)
            report = json.loads((out / "report.json").read_text())
            self.assertEqual(len(report["scope_rejections"]), 4)
            self.assertEqual(len(report["read_rejections"]), 6)
            self.assertTrue(report["headerless_csv_value_rejected"])
