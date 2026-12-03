import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.run_development_region_encoders import load_fields, pool_cases, score_pairs, summarize_case
from weldstudy.xml_audit import sha256_file


class RegionEncoderTests(unittest.TestCase):
    def test_raw_half_open_crops_and_missing_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            array = np.arange(28, dtype=np.uint16).reshape(4, 7) + 32000
            sample = folder / "example.npy"
            np.save(sample, array)
            record = {"array_sha256": sha256_file(sample), "width": 7, "height": 4,
                      "whole": [0, 0, 7, 4], "roi": [2, 0, 5, 2], "context": None}
            fields = load_fields({"images": {"example": record}}, folder)
            np.testing.assert_array_equal(fields["example", "roi"], array[:2, 2:5])
            np.testing.assert_array_equal(fields["example", "whole"], array)
            self.assertNotIn(("example", "context"), fields)

    def test_matched_denominators_and_equal_configuration_weight(self):
        pages, vectors = {}, {}
        for pair, stratum, views in (("p", "same", ("whole", "roi", "context")),
                                     ("q", "apart", ("whole", "roi"))):
            for view in views:
                name = pair + view
                pages[name] = {"parent_page": pair, "stratum": stratum, "view": view,
                               "A": pair + "L", "B": pair + "R", "class_pair": ["c1", "c2"]}
                vectors[pair + "L", view] = np.array([1., 0.])
                vectors[pair + "R", view] = np.array([0., 1.] if view == "context" else [1., 0.])
        first = summarize_case(score_pairs(pages, vectors))
        self.assertEqual(first["complete_groups"]["all"]["pairs"], 1)
        self.assertEqual(first["complete_groups"]["apart"]["pairs"], 0)
        self.assertIsNone(first["same_minus_apart"]["roi"])
        vectors["pR", "roi"], vectors["pR", "context"] = vectors["pR", "context"], vectors["pR", "roi"]
        second = summarize_case(score_pairs(pages, vectors))
        self.assertEqual(second["complete_groups"]["c1 / c2 | same"]["roi_minus_context"], -1.)
        combined = pool_cases([first, second])
        self.assertEqual(combined["complete_groups"]["all"]["roi_minus_context"], 0.)
        self.assertEqual(combined["complete_groups"]["all"]["delta_signs"], {"positive": 1, "negative": 1, "zero": 0})

    def test_same_minus_apart_is_difference_of_group_means(self):
        def row(stratum, value):
            return {"stratum": stratum, "class_pair": ["p", "q"],
                    "cosines": {"roi": value, "whole": .5, "context": .1}}
        result = summarize_case({"a": row("same", .9), "b": row("apart", .2), "c": row("apart", .4)})
        self.assertAlmostEqual(result["same_minus_apart"]["roi"], .6)
        self.assertAlmostEqual(result["complete_groups"]["all"]["roi_minus_context"], .4)
