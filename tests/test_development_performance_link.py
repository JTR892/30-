import unittest

from scripts.score_development_performance_link import (
    GRID, METRICS, average_ranks, centered_rank_correlation, rank_correlation, summarize,
)


def archives():
    dose_rows, ari_rows = [], []
    for i, (updates, size, seed) in enumerate(sorted(GRID)):
        key = dict(updates=updates, size=size, seed=seed)
        x = (i - 1) / 16
        dose_rows.append(dict(**key, full=x, half=-x))
        for metric in METRICS:
            y = x if metric == "defect_ari" else -x
            ari_rows.append(dict(**key, fit="common", metric=metric, baseline=0.0, spatial=y, delta=y))
            ari_rows.append(dict(**key, fit="own", metric=metric, baseline=0.0, spatial=-y, delta=-y))
    dose = dict(study_id="FC-P09", unique_images=29, architecture_interaction=dict(conditions=dose_rows))
    holdout = dict(study_id="FC-P04", sample_count=2049, defect_count=941, cells=list(reversed(ari_rows)))
    return dose, holdout


class DevelopmentPerformanceLinkTests(unittest.TestCase):
    def test_matching_by_key_and_fit_in_shuffled_rows(self):
        result = summarize(*archives())
        self.assertEqual(len(result["conditions"]), 12)
        self.assertAlmostEqual(result["primary"]["spearman"], 1)
        for item, expected in zip(result["secondary"], [-1, -1, 1]):
            self.assertAlmostEqual(item["spearman"], expected)
        for item in result["leave_one_seed_out"]:
            self.assertEqual(item["settings"], 8)
            self.assertAlmostEqual(item["spearman"], 1)
        self.assertAlmostEqual(result["within_cell_centered_global_ranks"], 1)
        self.assertEqual(result["positive_full_signs"], dict(settings=10, positive=10, zero=0, negative=0))
        self.assertEqual(result["cell_means"][0]["full"], 0)

    def test_midrank_ties_zero_variance_and_sign_ties(self):
        self.assertEqual(average_ranks([2, 1, 4, 2]), [2.5, 1, 4, 2.5])
        self.assertAlmostEqual(rank_correlation([0, 0, 1], [3, 2, 1]), -(3 ** .5) / 2)
        self.assertIsNone(rank_correlation([0] * 3, [1, 2, 3]))
        dose, holdout = archives()
        for row in holdout["cells"]:
            row["spatial"] = row["delta"] = 0
        result = summarize(dose, holdout)
        self.assertEqual(result["positive_full_signs"], dict(settings=10, positive=0, zero=10, negative=0))
        self.assertIsNone(result["within_cell_centered_global_ranks"])

    def test_global_ranks_centered_by_cell_not_ranked_within_cell(self):
        rows = [dict(size=i // 3, updates=1, full=i, defect_ari=y)
                for i, y in enumerate([1, 6, 3, 5, 4, 2])]
        self.assertAlmostEqual(centered_rank_correlation(rows), -(3 / 208) ** 0.5)
        dose, holdout = archives()
        for row in dose["architecture_interaction"]["conditions"]:
            row["full"] = row["updates"] + row["size"]
        self.assertIsNone(summarize(dose, holdout)["within_cell_centered_global_ranks"])

    def test_incomplete_duplicate_or_inconsistent_inputs(self):
        dose, holdout = archives()
        rows = dose["architecture_interaction"]["conditions"]
        row = rows.pop()
        with self.assertRaisesRegex(ValueError, "grid"):
            summarize(dose, holdout)
        rows.extend([row, row])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize(dose, holdout)
        rows.pop()
        next(row for row in holdout["cells"] if row["fit"] == "common")["spatial"] += 0.01
        with self.assertRaisesRegex(ValueError, "delta"):
            summarize(dose, holdout)


if __name__ == "__main__":
    unittest.main()
