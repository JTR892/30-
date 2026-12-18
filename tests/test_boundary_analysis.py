import itertools
import unittest
from collections import Counter
from pathlib import Path

from scripts.boundary_analysis import HOME, official, read, describe
from scripts.boundary_figures import paired_scatter, slope, flow, defect, table_sources
from scripts.verify_boundary import maximum_overlap, verify


class TestStudyEvidence(unittest.TestCase):
    def test_public_replay(self):
        verify(HOME)

    def test_pair_counts_conserve_both_denominators(self):
        row = describe(10, 4, 3, 2)
        self.assertEqual((row["kept"], row["split"], row["merged"], row["apart"]), (2, 2, 1, 5))
        self.assertAlmostEqual(row["ari"], 8/23)
        self.assertAlmostEqual(row["split_rate"], .5)
        self.assertAlmostEqual(row["merge_rate"], 1/6)
        with self.assertRaises(ValueError):
            describe(10, 8, 9, 4)
        for r in official()["pairs.csv"]:
            # Eq. (2). The sign follows the within/between gap, the magnitude also depends on Q.
            same, diff = r["same"], r["different"]
            q = r["kept"] + r["merged"]
            num = same * diff * (r["keep_rate"] - r["merge_rate"])
            denom = (same + q) * (same + diff) / 2 - same * q
            self.assertGreater(denom, 0)
            self.assertAlmostEqual(num / denom, r["ari"], places=14)

    def test_best_alignment_not_greedy(self):
        rows = [[8, 7, 1], [6, 1, 2], [0, 1, 3]]
        self.assertEqual(maximum_overlap(rows), 16)
        self.assertEqual(maximum_overlap(rows),
                         max(sum(r[j] for r, j in zip(rows, p)) for p in itertools.permutations(range(3))))

    def test_claims_are_scope_specific(self):
        rows = official()["paired.csv"]
        for scope, expected in [("defect_ari", (8, 7, 0, 0)), ("ari", (6, 6, 1, 2))]:
            group = [x for x in rows if x["metric"] == scope and (x["size"], x["fit"]) != (1104, "own")]
            counts = Counter((r["d_split_rate"] < 0, r["d_merge_rate"] < 0) for r in group)
            self.assertEqual(tuple(counts[k] for k in [(False, True), (True, False), (True, True), (False, False)]),
                             expected)
            if scope == "defect_ari":
                self.assertTrue(all(r["d_ari"]*r["d_merge_rate"] < 0 for r in group))
        large = [r for r in official()["fit_shift.csv"] if r["size"] == 4416 and r["metric"] == "defect_ari"]
        self.assertTrue(all(r["common_gain"]*r["own_gain"] > 0 for r in large))
        self.assertGreater(sum(r["common_gain"] for r in large), 0)
        self.assertLess(sum(r["own_gain"] for r in large), 0)

    def test_diagnostic_record_counts_not_image_counts(self):
        rows = read(HOME/"geometry.csv")
        for scope, n, changed in [("threefold", 192, 67), ("expanded", 1011, 541)]:
            part = [r for r in rows if r["start"] == "B4p" and r["scope"] == scope]
            self.assertEqual(sum(int(r["n"]) for r in part), n*32)
            self.assertEqual(sum(int(r["crossed"]) for r in part), changed)

    def test_all_plots_and_tables_match_sources(self):
        folder = Path(__file__).resolve().parents[1]/"paper/figures/boundary"
        outputs = {"pairs": paired_scatter(HOME), "fit": slope(HOME), "pore": defect(HOME), "crossing": flow(HOME)}
        outputs.update({"table_"+k: v for k, v in table_sources(HOME).items()})
        for name, rows in outputs.items():
            contents = (folder/(name+".tex")).read_text(encoding="utf-8").splitlines()
            self.assertEqual(contents[1:], rows, name)
