import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from weldstudy.fixed_corpus_scale import CountedPrefix, run
from weldstudy.review_tasks import write_json
from weldstudy.synthetic_run import write_fixture
from weldstudy.xml_audit import sha256_file


class FixedCorpusScaleTests(unittest.TestCase):
    def test_nested_read_budget_and_common_fit_freeze(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            view = root / "view"
            fixture = write_fixture(view, 16, 71)
            with self.assertRaises(IndexError):
                CountedPrefix(fixture, 8)[8]
            plan_path = root / "plan.json"
            plan = {"study_id": "synthetic-scale", "cohort_size": 16, "sizes": [8, 16], "common_count": 8,
                    "repeats": [{"initialization_seed": 17, "order_seed": 101, "augmentation_seed": 102}],
                    "attention_at": "layer4", "device": "cpu", "image_size": [64, 96],
                    "hidden_dim": 32, "projection_dim": 16, "brightness_jitter": 0.12, "flip_probability": 0.5,
                    "batch_size": 4, "updates": 4, "learning_rate": 0.005, "momentum": 0.9, "temperature": 0.2,
                    "k": 3, "kmeans_seed": 0}
            write_json(plan_path, plan)
            seal = root / "seal.json"
            write_json(seal, {"study_id": plan["study_id"], "plan_sha256": sha256_file(plan_path),
                              "manifest_sha256": sha256_file(view / "samples.csv"),
                              "array_sha256": {r["sample_id"]: sha256_file(view / r["array_file"])
                                               for r in fixture.samples}})
            output = root / "run"
            run(plan_path, view, seal, output)
            proof = json.loads((output / "outputs_frozen.json").read_text())
            self.assertEqual(proof["paired_runs"], ["seed17-n8", "seed17-n16"])
            self.assertTrue(all(sha256_file(output / name) == value for name, value in proof["files"].items()))
            for size in plan["sizes"]:
                saved = output / f"seed17-n{size}"
                pair = json.loads((saved / "pair_summary.json").read_text())
                self.assertEqual(pair["array_reads_by_row"], [2 * (16 // size + 1)] * size)
                for model in ("baseline", "spatial"):
                    with np.load(saved / f"{model}_common.npz", allow_pickle=False) as common, \
                         np.load(saved / f"{model}_clusters.npz", allow_pickle=False) as own:
                        np.testing.assert_array_equal(common["sample_ids"], own["sample_ids"][:8])
                        self.assertEqual(common["assignments"].shape, (8,))
                        if size == 8:
                            np.testing.assert_array_equal(common["assignments"], own["assignments"])
                        distances = np.square(own["features"][:8, None] - common["centers"][None]).sum(axis=2)
                        np.testing.assert_array_equal(common["assignments"], distances.argmin(axis=1))
