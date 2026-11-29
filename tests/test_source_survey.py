"""Checks for the source survey's candidate and content predicates."""

from itertools import combinations
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from weldstudy.source_survey import closest_hash_pairs, exact_overlap, read_jsonl, sampled_correlation, survey


class SourceSurveyTests(unittest.TestCase):
    def test_hash_search_counts_pairs_and_uses_shape_for_ties(self):
        hashes = [0, 0, 1, 1, 31, (1 << 64) - 1]
        shapes = [(20, 40), (21, 40), (80, 75), (20, 40), (19, 40), (40, 40)]
        counts, nearest, pairs = closest_hash_pairs(hashes, shapes)
        distances = [(first ^ second).bit_count() for first, second in combinations(hashes, 2)]
        self.assertEqual(counts, [distances.count(i) for i in range(5)])
        self.assertEqual(nearest, {0: 1, 1: 0, 2: 3, 3: 2, 4: 3})
        self.assertEqual(pairs, {(0, 1), (2, 3), (3, 4)})

    def test_offset_for_partial_crop_and_both_argument_orders(self):
        pixels = np.random.default_rng(16).integers(0, 65536, (190, 230), dtype=np.uint16)
        first, second = pixels[:150, :160], pixels[30:170, 21:181]
        self.assertEqual(exact_overlap(first, second), (30, 21, 120 * 139))
        self.assertEqual(exact_overlap(second, first), (-30, -21, 120 * 139))
        self.assertIsNone(exact_overlap(first, pixels[100:, 100:]))

    def test_correlation_is_not_a_content_link(self):
        original = np.random.default_rng(27).integers(300, 50000, (120, 160), dtype=np.uint16)
        bright = original + np.uint16(19)
        self.assertAlmostEqual(sampled_correlation(original, bright), 1.0)
        self.assertIsNone(exact_overlap(original, bright))
        flat = np.full(original.shape, 7, dtype=np.uint16)
        self.assertIsNone(exact_overlap(flat, flat))
        self.assertIsNone(sampled_correlation(flat, flat))

    def test_held_content_bridges_two_candidate_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root, audit, screening = [base / part for part in ("raw", "audit", "screening")]
            vault = screening / "private_reference"
            for path in (root, audit, vault):
                path.mkdir(parents=True)
            rng = np.random.default_rng(29)
            full = rng.integers(0, 65536, (100, 280), dtype=np.uint16)
            rows, groups = [], []
            for index, offset in enumerate((0, 60, 120)):
                pixels = full[:, offset:offset + 160].copy()
                metadata = json.dumps([0, pixels.shape, pixels.dtype.str], separators=(",", ":")).encode()
                digest = hashlib.sha256(metadata + pixels.tobytes()).hexdigest()
                image_id, filename = f"sample-{index}", f"sample_0_{index}.tif"
                Image.fromarray(pixels).save(root / filename)
                source = {"image_id": image_id, "image_path": filename, "dhash": f"{index:016x}",
                          "pixel_sha256": digest, "xml_source_path": "historical_example.tif",
                          "tiff_metadata": {}, "height": 100, "width": 160}
                groups.append({"representative_image_id": image_id, "member_image_ids": [image_id], "member_count": 1,
                               "dhash": source["dhash"], "pixel_sha256": digest, "eligible_candidate": index != 1})
                rows.append(source)
            (audit / "summary.json").write_text(json.dumps({"dataset_root": str(root)}))
            (audit / "images.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            (vault / "content_groups.jsonl").write_text("".join(json.dumps(group) + "\n" for group in groups))
            result = survey(audit, screening, base / "result")
            self.assertEqual(result["exact_distinct_content_links"], 2)
            self.assertEqual(result["examined_pairs"], 3)
            self.assertEqual(result["mixed_content_components"], 1)
            self.assertEqual(result["candidate_contents_with_unverified_source"], 2)
            self.assertEqual(read_jsonl(base / "result/content_components.jsonl")[0]["member_image_ids"],
                             ["sample-0", "sample-1", "sample-2"])
