import hashlib
import unittest

from scripts.prepare_receipt_holdout import allocate


class HoldoutAllocationTest(unittest.TestCase):
    def test_connected_roles_and_full_component_ranking(self):
        ids = list("abcdefghijk")
        groups = [{"representative_image_id": s.upper(), "sample_id": s, "eligible_candidate": s not in "ac",
                   "xml_variant_difference": s == "j"} for s in ids]
        evidence = [{"representative_image_id": s.upper(), "digital_component_anchor": s.upper(),
                     "recorded_relation_ids": ["family"] if s in "fg" else [],
                     "appearance_lead_neighbors": ["B"] if s == "c" else []} for s in ids]
        pairs = [{"first_image_id": a, "second_image_id": b} for a, b in (("C", "D"), ("A", "F"), ("J", "K"))]
        # a/f/g shares a group with the ineligible minimum a. b/c/d includes an ineligible bridge c.
        anchors = ("a", "e", "h", "i", "j")
        seed = next(i for i in range(1000)
                    if min(anchors, key=lambda a: hashlib.sha256(f"{i}:{a}".encode()).digest()) == "a"
                    and min(("f", *anchors[1:]), key=lambda a: hashlib.sha256(f"{i}:{a}".encode()).digest()) != "f")
        selected, roles, _ = allocate(groups, evidence, pairs, {"b"}, seed, 1)
        self.assertEqual(selected, ["f", "g"])
        indexed = {r["anchor"]: r for r in roles}
        self.assertEqual(indexed["b"]["eligible_members"], ["b", "d"])
        self.assertEqual(indexed["b"]["role"], "development_linked")
        self.assertEqual(indexed["a"]["role"], "holdout")
        self.assertEqual(indexed["j"]["eligible_members"], ["k"])
        self.assertEqual(indexed["j"]["role"], "reserve")
