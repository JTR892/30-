import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from weldstudy.fixed_corpus_pilot import run, sealed_dataset
from weldstudy.review_tasks import write_json
from weldstudy.synthetic_run import write_fixture
from weldstudy.xml_audit import sha256_file


class FixedCorpusPilotTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.view = self.root / "view"
        dataset = write_fixture(self.view, 12, 71)
        self.plan = self.root / "plan.json"
        write_json(self.plan, {
            "study_id": "synthetic-test", "cohort_size": 12, "device": "cpu", "attention_at": "layer4",
            "hidden_dim": 32, "projection_dim": 16, "initialization_seed": 17, "order_seed": 101,
            "augmentation_seed": 102, "image_size": [64, 96], "brightness_jitter": 0.12,
            "flip_probability": 0.5, "batch_size": 4, "updates": 3, "learning_rate": 0.005,
            "momentum": 0.9, "temperature": 0.2, "k": 3, "kmeans_seed": 0,
        })
        self.seal = self.root / "seal.json"
        write_json(self.seal, {
            "study_id": "synthetic-test", "plan_sha256": sha256_file(self.plan),
            "manifest_sha256": sha256_file(self.view / "samples.csv"),
            "array_sha256": {row["sample_id"]: sha256_file(self.view / row["array_file"])
                             for row in dataset.samples},
        })

    def test_changed_pixels_do_not_pass_input_seal(self):
        _, dataset = sealed_dataset(self.plan, self.view, self.seal)
        first = self.view / dataset.samples[0]["array_file"]
        array = np.load(first, allow_pickle=False)
        array[0, 0] ^= np.uint16(1)
        np.save(first, array, allow_pickle=False)
        with self.assertRaisesRegex(ValueError, "sealed sample set"):
            sealed_dataset(self.plan, self.view, self.seal)

    def test_pair_trains_and_freezes_same_cohort_without_references(self):
        out = self.root / "run"
        run(self.plan, self.view, self.seal, out)
        summary = json.loads((out / "training_summary.json").read_text())
        self.assertEqual(len(summary["same_batch_digests"]), 3)
        self.assertTrue(summary["shared_initial_state_verified"])
        for result in summary["runs"].values():
            self.assertEqual(result["per_image_exposures"], [1] * 12)
            self.assertEqual(sum(result["cluster_sizes"]), 12)
        frozen = json.loads((out / "outputs_frozen.json").read_text())
        self.assertEqual(frozen["files"], {name: sha256_file(out / name) for name in (
            "baseline.pt", "spatial.pt", "baseline_clusters.npz", "spatial_clusters.npz", "training_summary.json",
        )})
