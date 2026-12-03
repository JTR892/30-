from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from scripts.score_development_regions import main, observations, summarize
from weldstudy.xml_audit import sha256_file


class RegionReadingTests(unittest.TestCase):
    def test_paired_endpoint_uses_available_geometry_and_handles_missing_scores(self):
        pages = {}
        for pid, views in (("P01", ("whole", "roi", "context")), ("P02", ("whole", "roi"))):
            for v in views:
                pages[pid + v] = dict(parent_page=pid, view=v, class_pair=["x","y"], stratum="same")
        records = {
            r: {p: {"score": 1, "class_text": None} for p in pages} for r in ("a", "b")}
        records["a"]["P01roi"]["score"] = 2
        records["b"]["P01context"]["score"] = None
        result = summarize(pages, records)["groups"]["all"]
        self.assertEqual(result["all_three_available"], 1)
        self.assertEqual(result["views"]["whole"]["a"]["available"], 2)
        self.assertEqual(result["views"]["context"]["agreement"]["both_assessable"], 0)
        self.assertEqual(result["contrasts"]["roi_minus_context"]["a"]["higher"], 1)
        self.assertEqual(result["contrasts"]["roi_minus_context"]["b"]["missing_score"], 1)
        self.assertEqual(result["contrasts"]["context_minus_whole"]["a"]["equal"], 1)

    def test_each_anonymous_page_is_scored_exactly_once(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"record.json"
            row = {"page": "R001", "score": None, "note": "No distinguishable local feature", "class_text": None}
            path.write_text(json.dumps({"reader": "b", "pages": [row]}))
            self.assertEqual(observations(path, "b", {"R001"})["R001"]["score"], None)
            with self.assertRaisesRegex(ValueError, "every"):
                observations(path, "b", {"R001", "R002"})
            path.write_text(json.dumps({"reader":"b", "pages":[row,row]}))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                observations(path, "b", {"R001"})

    def test_lock_precedes_grouped_scoring_and_rejects_edited_submission(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("ratings", "private", "blinded"):
                (root / name).mkdir()
            plan = root / "plan.json"
            plan.write_text(json.dumps({"study_id": "example"}))
            form = root / "ratings/READING_FORM.txt"
            form.write_text("Assess shape.")
            image = root / "blinded/R001.png"
            image.write_bytes(b"synthetic-blind-page")
            key = root / "private/regions.json"
            key.write_text(json.dumps({"pages": {"R001": {"parent_page": "p", "view": "whole",
                                                           "class_pair": ["x", "y"], "stratum": "same"}}}))
            freeze = {"study_id": "example", "plan_sha256": sha256_file(plan), "regions_sha256": sha256_file(key),
                      "page_sha256": {image.name: sha256_file(image)}}
            (root / "private/packet_freeze.json").write_text(json.dumps(freeze))
            record = {"page": "R001", "score": 2, "note": "Both similar.", "class_text": None}
            for reader in ("a", "b"):
                path = root / "ratings" / f"reader_{reader}.json"
                path.write_text(json.dumps({"reader": reader, "pages": [record]}))
            with self.assertRaises(FileNotFoundError):
                main("score", root, plan, form)
            main("lock", root, plan, form)
            record["score"] = 0
            path.write_text(json.dumps({"reader": "b", "pages": [record]}))
            with self.assertRaisesRegex(ValueError, "changed after lock"):
                main("score", root, plan, form)
