from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from scripts.prepare_development_regions import display_plane, local_fields, page_map, raster_box, render_page


class DevelopmentRegionTests(unittest.TestCase):
    def test_closed_native_box_including_clipping_and_subpixel_empty(self):
        self.assertEqual(raster_box([-1.8, 2.1, 7.8, 10], 6, 9), [0, 3, 6, 9])
        self.assertEqual(raster_box([2, 3, 2, 3], 5, 8), [2, 3, 3, 4])
        self.assertIsNone(raster_box([2.1, 3.1, 2.8, 3.9], 5, 8))
        self.assertEqual(local_fields([[2.1, 3.1, 2.8, 3.9]], 5, 8), (None, None))

    def test_largest_tie_and_shortest_translation_avoids_other_boxes(self):
        boxes = [[5,6,8,7], [9,7,12,8], [6,4,6,4]]
        roi, neighbor = local_fields(boxes, 20, 15)
        self.assertEqual(roi, [5,6,9,8])
        self.assertEqual(neighbor, [5,8,9,10])
        self.assertEqual(local_fields(list(reversed(boxes)), 20, 15), (roi, neighbor))
        self.assertEqual(local_fields([[5,5,6,6]], 12, 12)[1], [3,5,5,7])
        self.assertIsNone(local_fields([[0,0,9,9]], 10, 10)[1])

    def test_registered_available_views_randomization_is_order_invariant(self):
        parent = {n: {"A":{"sample_id":"a"}, "B":{"sample_id":n}, "class_pair":["F","U"], "stratum":"same"}
                  for n in ("P02","P01")}
        roi = [1,1,2,2]
        images = {sample: {"whole":[0,0,4,4], "roi":roi, "context":roi if sample != "P01" else None}
                  for sample in ("a", "P01","P02")}
        views = ["whole","roi","context"]
        result = page_map(parent, images, 13, views)
        self.assertEqual(result, page_map(dict(reversed(list(parent.items()))), images, 13, views))
        self.assertEqual(set(result), {f"R{i:03d}" for i in range(1,6)})
        self.assertEqual({(p["parent_page"],p["view"]) for p in result.values()},
                         {("P01","roi"),("P01","whole"),("P02","roi"),("P02","whole"),("P02","context")})
        for p in result.values():
            self.assertEqual({p["A"], p["B"]}, {"a",p["parent_page"]})

    def test_windowed_crop_keeps_absolute_tone_and_polarity(self):
        px = np.arange(64, dtype=np.uint16).reshape(8,8)
        region = {"width":8,"height":8,"roi":[2,4,3,5],"window":[0,63]}
        self.assertEqual(display_plane(np.array([1,2,3],dtype=np.uint16), [2,2]).tolist(), [0,128,255])
        page = {"view":"roi","A":"one","B":"two"}
        with TemporaryDirectory() as temporary:
            path = Path(temporary)/"R001.png"
            pos = render_page("R001", page, {"one":region,"two":region}, {"one":px,"two":px}, path)
            with Image.open(path) as image:
                self.assertFalse(image.info)
                plane = np.asarray(image)
            for side in ["A","B"]:
                sample = round(255 * 34/63)
                for i,(x,y,w,h) in enumerate(pos[side]):
                    self.assertEqual((w,h), (470,470))
                    self.assertTrue(np.all(plane[y:y+h,x:x+w] == (255-sample if i else sample)))
