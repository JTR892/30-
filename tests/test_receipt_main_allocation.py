import unittest

from scripts.prepare_receipt_main import allocate


class ReceiptMainAllocationTests(unittest.TestCase):
    def test_previous_evaluation_and_linked_contents_stay_out_of_new_evaluation(self):
        def group(anchor, role, members):
            return {"anchor": anchor, "role": role, "eligible_members": members,
                    "all_members": [*members, anchor + "-ineligible-bridge"]}

        groups = [group("dev", "development_linked", ["a", "b", "c"]),
                  group("old", "holdout", ["old1", "old2"]),
                  group("new1", "reserve", ["x1", "x2"]),
                  group("new2", "reserve", ["y1", "y2"])]
        result = allocate(groups, count=2, calibration_target=1)
        self.assertEqual(result, allocate(list(reversed(groups)), count=2, calibration_target=1))
        self.assertEqual(len(result["train"]), 2)
        self.assertTrue(set(result["train"]) < {"a", "b", "c"})
        # Reaching the first calibration image admits that component's second image too.
        self.assertCountEqual([result["calibration"], result["final"]], [["x1", "x2"], ["y1", "y2"]])
        self.assertTrue({"old1", "old2"}.isdisjoint(result["train"] + result["calibration"] + result["final"]))
