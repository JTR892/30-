import unittest

from scripts.score_development_blind_review import point_inside, summarize


class BlindScoringTests(unittest.TestCase):
    def test_raw_point_geometry_and_no_localization(self):
        image = {"width": 200, "height": 100, "boxes": [[80, 20, 100, 30], [140, 50, 150, 60]]}
        self.assertTrue(point_inside([0.5, 0.3], image))
        self.assertTrue(point_inside([0.72, 0.55], image))
        self.assertFalse(point_inside([0.5, 0.5], image))
        self.assertIsNone(point_inside(None, image))

    def test_decimal_point_on_inclusive_xml_edge(self):
        image = {"width": 100, "height": 100, "boxes": [[29, 17.4, 50, 40]]}
        self.assertTrue(point_inside([0.29, 0.174], image))
        self.assertFalse(point_inside([0.2899, 0.174], image))

    def test_unassessable_and_repeated_appearances(self):
        image = {"width": 100, "height": 100, "boxes": [[15, 15, 25, 25]]}
        page = {"class_pair": ["a", "b"], "stratum": "same", "votes": 13,
                "A": {**image, "sample_id": "a1", "label": "a"}, "B": {**image, "sample_id": "b1", "label": "b"}}
        side = {"point": [0.2, 0.2], "limitation": "none", "visibility": "weak",
                "morphology": "spot", "embedded_class_text": None}
        row = {"A": side, "B": {**side, "point": None}, "similarity": None}
        key = {"candidate_counts": [], "pages": {"P01": page, "P02": {**page, "B": {**page["B"], "sample_id": "b2"}}}}
        readings = {"reader_a": {"P01": row, "P02": {**row, "similarity": 0}},
                    "reader_b": {"P01": row, "P02": {**row, "similarity": 1}}}
        result = summarize(key, readings)
        self.assertEqual(result["distinct_images"], 3)
        self.assertEqual(result["uses_per_image"], {2: 1, 1: 2})
        self.assertEqual(result["agreement"]["both_assessable"], 1)
        self.assertEqual(result["agreement"]["exact_including_unassessable"], 1)
        self.assertEqual(result["appearance"]["reader_a"]["same"], {"unassessable": 1, "0": 1})
        self.assertEqual(result["point_results"]["reader_a"], {"hit": 2, "unlocalized": 2})
        self.assertEqual(result["visibility"]["reader_a"], {"weak": 4})
