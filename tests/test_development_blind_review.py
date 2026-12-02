from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from scripts.attach_blind_review_xml import verify_lock
from scripts.prepare_development_blind_review import render_page, sample_pairs
from weldstudy.xml_audit import sha256_file


class DevelopmentBlindReviewTests(unittest.TestCase):
    def test_reader_lock_binds_individual_records_and_pages(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("private", "ratings", "blinded"):
                (root / folder).mkdir()
            plan = root / "plan.json"
            plan.write_text("{}")
            selection = root / "private/selection.json"
            selection.write_text("{}")
            page = root / "blinded/P01.png"
            page.write_bytes(b"synthetic page")
            readers = [root / "ratings" / f"reader_{letter}.json" for letter in "ab"]
            for path in readers:
                path.write_text('{"complete": true}')
            packet = dict(study_id="example", plan_sha256=sha256_file(plan),
                          frozen_utc="2026-01-01T01:00:00+00:00", selection_sha256=sha256_file(selection),
                          page_sha256={page.name: sha256_file(page)})
            (root / "private/packet_freeze.json").write_text(json.dumps(packet))
            lock = dict(study_id="example", plan_sha256=sha256_file(plan), locked_utc="2026-01-01T02:00:00+00:00",
                        packet_sha256=packet["page_sha256"], ratings_sha256={p.name: sha256_file(p) for p in readers})
            lock_path = root / "ratings_lock.json"
            lock_path.write_text(json.dumps(lock))
            self.assertEqual(verify_lock(plan, root)["ratings_lock_sha256"], sha256_file(lock_path))
            readers[1].write_text('{"complete": false}')
            with self.assertRaisesRegex(ValueError, "reader files"):
                verify_lock(plan, root)
            readers[1].write_text('{"complete": true}')
            page.write_bytes(b"changed page")
            with self.assertRaisesRegex(ValueError, "Blind packet"):
                verify_lock(plan, root)

    def test_votes_tie_and_distinct_nonrepeating_pairs(self):
        ids = ["z","y","x","w","v","u"]
        labels = ["L","L","M","M","N","N"]
        items = np.zeros((24,6), dtype=int)
        items[:,1::2]=1
        items[:12,2]=1
        a, counts = sample_pairs(ids,labels,items,["L","M","N"],11,2)
        b, counts_again = sample_pairs(ids[::-1],labels[::-1],items[:,::-1],["L","M","N"],11,2)
        self.assertEqual((a,counts),(b,counts_again))
        self.assertEqual(counts[0],{"class_pair":["L","M"],"same":1,"apart":1,"tie":2})
        candidates = set()
        for row in a.values():
            key = tuple(sorted((row["A"], row["B"])))
            self.assertNotIn(key,candidates)
            candidates.add(key)
            v = sum(items[:,ids.index(key[0])] == items[:,ids.index(key[1])])
            self.assertEqual(v,row["votes"])
            self.assertNotEqual(v,12)
            self.assertEqual(row["stratum"],"same" if v>12 else "apart")
        self.assertEqual(Counter(r["stratum"] for r in a.values()),Counter(same=4,apart=4))

    def test_original_and_inverse_have_matching_field_geometry(self):
        with TemporaryDirectory() as tmp:
            a=np.arange(8192,dtype=np.uint16).reshape(64,128)
            path=Path(tmp)/"P01.png"
            meta=render_page("P01",{"A":a,"B":a.T},path)
            with Image.open(path) as im:
                self.assertFalse(im.info)
                dst=np.array(im)
            for k in ("A","B"):
                (x,y,w,h),(u,v,w2,h2)=meta[k]["field_xywh"]
                self.assertEqual((x,w,h),(u,w2,h2))
                self.assertAlmostEqual(w/h, meta[k]["width"]/meta[k]["height"],places=2)
                np.testing.assert_array_equal(255-dst[y:y+h,x:x+w],dst[v:v+h,x:x+w])
