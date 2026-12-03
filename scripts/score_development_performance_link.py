"""Relate FC-P09 spatial sensitivity to FC-P04 common-fit ARI across archived settings."""

import argparse
from collections import Counter
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import StatisticsError, correlation, mean


UPDATES = (128, 512)
SIZES = (512, 2048)
SEEDS = (17, 42, 101)
GRID = set(product(UPDATES, SIZES, SEEDS))
METRICS = ("defect_ari", "ari")
DOSES = ("full", "half")


def setting(row):
    return row["updates"], row["size"], row["seed"]


def keyed(rows):
    indexed = {}
    for row in rows:
        key = setting(row)
        if key in indexed:
            raise ValueError(f"Duplicate archived setting: {key}")
        indexed[key] = row
    if set(indexed) != GRID:
        raise ValueError("Setting keys differ from the registered twelve-setting grid")
    return indexed


def joined_conditions(dose, holdout):
    if (dose["study_id"], dose["unique_images"]) != ("FC-P09", 29):
        raise ValueError("Expected the 29-image FC-P09 sensitivity archive")
    if (holdout["study_id"], holdout["sample_count"], holdout["defect_count"]) != ("FC-P04", 2049, 941):
        raise ValueError("Expected the registered FC-P04 evaluation populations")
    x_rows = keyed(dose["architecture_interaction"]["conditions"])
    y_rows = {}
    for metric in METRICS:
        y_rows[metric] = keyed(row for row in holdout["cells"] if row["fit"] == "common" and row["metric"] == metric)
    conditions = []
    for key in sorted(GRID):
        updates, size, seed = key
        record = dict(updates=updates, size=size, seed=seed)
        for name in DOSES:
            record[name] = x_rows[key][name]
        for name in METRICS:
            y = y_rows[name][key]
            if y["delta"] != y["spatial"] - y["baseline"]:
                raise ValueError("Archived ARI delta differs from spatial minus baseline")
            record[name] = y["delta"]
        if not all(isfinite(record[name]) for name in DOSES + METRICS):
            raise ValueError("Nonfinite setting value")
        conditions.append(record)
    return conditions


def average_ranks(values):
    counts = Counter(values)
    ranks = {}
    lower = 0
    for value in sorted(counts):
        ranks[value] = lower + (counts[value] + 1) / 2
        lower += counts[value]
    return [ranks[value] for value in values]


def rank_correlation(x, y):
    try:
        return correlation(average_ranks(x), average_ranks(y))
    except StatisticsError:
        return None  # A constant rank vector has no defined correlation.


def centered_rank_correlation(rows):
    cells = [(row["size"], row["updates"]) for row in rows]
    residuals = []
    for name in ("full", "defect_ari"):
        ranks = average_ranks([row[name] for row in rows])
        means = {cell: mean(r for c, r in zip(cells, ranks) if c == cell) for cell in set(cells)}
        residuals.append([r - means[c] for r, c in zip(ranks, cells)])
    try:
        return correlation(*residuals)
    except StatisticsError:
        return None


def association(rows, dose, metric):
    rho = rank_correlation([row[dose] for row in rows], [row[metric] for row in rows])
    return {"dose": dose, "metric": metric, "settings": len(rows), "spearman": rho}


def summarize(dose, holdout):
    rows = joined_conditions(dose, holdout)
    positive_x = [row["defect_ari"] for row in rows if row["full"] > 0]
    cell_means = []
    for updates, size in product(UPDATES, SIZES):
        members = [row for row in rows if (row["updates"], row["size"]) == (updates, size)]
        cell_means.append({"updates": updates, "size": size, "settings": len(members),
                           "full": mean(row["full"] for row in members),
                           "defect_ari": mean(row["defect_ari"] for row in members)})
    leave_one_seed_out = []
    for seed in SEEDS:
        retained = [row for row in rows if row["seed"] != seed]
        leave_one_seed_out.append({"omitted_seed": seed, **association(retained, "full", "defect_ari")})
    return {
        "study_id": "FC-P10",
        "conditions": rows,
        "primary": association(rows, "full", "defect_ari"),
        "secondary": [association(rows, dose_name, metric) for dose_name, metric in
                      (("half", "defect_ari"), ("full", "ari"), ("half", "ari"))],
        "within_cell_centered_global_ranks": centered_rank_correlation(rows),
        "leave_one_seed_out": leave_one_seed_out,
        "positive_full_signs": {"settings": len(positive_x), "positive": sum(y > 0 for y in positive_x),
                                "zero": sum(y == 0 for y in positive_x), "negative": sum(y < 0 for y in positive_x)},
        "cell_means": cell_means,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", type=Path, default=Path("docs/receipt_holdout_common_ari_20261202.json"))
    parser.add_argument("--dose", type=Path, default=Path("docs/development_matched_dose_summary_20261203.json"))
    parser.add_argument("--output", type=Path, help="Write the aggregate JSON to this path (default: stdout)")
    args = parser.parse_args()
    result = summarize(json.loads(args.dose.read_text()), json.loads(args.holdout.read_text()))
    output = json.dumps(result, indent=2, allow_nan=False)
    if args.output is None:
        print(output)
    else:
        args.output.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
