"""Reproduce the registered RC-M01 ARIs and comparisons from public aggregate pair counts."""

from fractions import Fraction
from itertools import product
import json
from math import comb, isclose
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 1e-12


def pair_score(row, supports):
    total, reference, cluster, joint = (row[name] for name in
                                       ("total_pairs", "reference_pairs", "cluster_pairs", "joint_pairs"))
    if not all(type(x) is int for x in (total, reference, cluster, joint)):
        raise ValueError("Pair counts must be integers")
    if total != comb(sum(supports), 2) or reference != sum(comb(n, 2) for n in supports):
        raise ValueError("Pair denominator or reference marginal disagrees with final class counts")
    if not (0 <= joint <= min(cluster, reference) and reference + cluster - joint <= total):
        raise ValueError("Incompatible co-cluster pair counts")
    if sum(n > 0 for n in supports) < 2:
        return None  # Registered rule for a single observed reference class.
    return Fraction(2 * (total * joint - reference * cluster),
                    total * (reference + cluster) - 2 * reference * cluster)


def index(rows, fields):
    keyed = {tuple(row[f] for f in fields): row for row in rows}
    if len(keyed) != len(rows):
        raise ValueError(f"Repeated row for {fields}")
    return keyed


def verify(plan, counts, report):
    if not plan["study_id"] == counts["study_id"] == report["study_id"] == "RC-M01":
        raise ValueError("Study identifiers disagree")
    sizes = plan["sizes"]
    seeds = [r["initialization_seed"] for r in plan["repeats"]]
    grid = list(product(sizes, seeds, ("common", "own"), ("ari", "defect_ari")))
    fields = ("size", "seed", "fit", "metric")
    pairs = index(counts["rows"], (*fields, "model"))
    cells = index(report["cells"], fields)
    if set(pairs) != {(*key, model) for key in grid for model in plan["models"]} or set(cells) != set(grid):
        raise ValueError("Settings differ from the registered matrix")
    classes = report["reference_counts"]["final"]
    support = {"ari": list(classes.values()),
               "defect_ari": [n for label, n in classes.items() if label != "无缺陷"]}
    if (sum(support["ari"]), sum(support["defect_ari"])) != (report["sample_count"], report["defect_count"]):
        raise ValueError("Population sizes disagree")
    errors = []

    def compare(actual, recorded, key):
        if actual is None or recorded is None:
            if actual is not None or recorded is not None:
                raise ValueError(f"Undefined score differs at {key}")
            return
        if not isclose(float(actual), recorded, abs_tol=TOLERANCE, rel_tol=0):
            raise ValueError(f"Numerical mismatch at {key}: {actual} vs {recorded}")
        errors.append(abs(float(actual) - recorded))

    calculated = {}
    for key in grid:
        values = {arm: pair_score(pairs[(*key, arm)], support[key[-1]]) for arm in plan["models"]}
        values["delta"] = None if values["baseline"] is None else values["spatial"] - values["baseline"]
        for name, value in values.items():
            compare(value, cells[key][name], (*key, name))
        calculated[key] = values

    results = index(report["cell_means"], ("size", "fit", "metric"))
    interactions = index(report["size_interactions"], ("fit", "metric"))
    fits_and_metrics = list(product(("common", "own"), ("ari", "defect_ari")))
    if set(results) != {(n, *fm) for n in sizes for fm in fits_and_metrics} or set(interactions) != set(fits_and_metrics):
        raise ValueError("Summary does not cover the registered conditions")
    for fit, metric in fits_and_metrics:
        for size in sizes:
            for name in ("baseline", "spatial", "delta"):
                values = [calculated[size, s, fit, metric][name] for s in seeds]
                average = None if None in values else mean(values)
                compare(average, results[size, fit, metric][name], (size, fit, metric, name))
        changes = []
        per_seed = index(interactions[fit, metric]["by_seed"], ("seed",))
        if set(per_seed) != {(s,) for s in seeds}:
            raise ValueError("Missing or extra interaction seed")
        for seed in seeds:
            low = calculated[sizes[0], seed, fit, metric]["delta"]
            high = calculated[sizes[-1], seed, fit, metric]["delta"]
            change = None if low is None else high - low
            compare(change, per_seed[(seed,)]["delta_large_minus_small"], (seed, fit, metric))
            changes.append(change)
        compare(None if None in changes else mean(changes), interactions[fit, metric]["mean"], (fit, metric))
    primary = results[sizes[-1], "common", "defect_ari"]
    if report["primary"] != primary:
        raise ValueError("Primary endpoint differs from the registered largest-size common-fit defect comparison")
    return {"study_id": plan["study_id"], "reconstructed_aris": len(pairs), "paired_rows": len(cells),
            "numeric_comparisons": len(errors), "max_absolute_difference": max(errors, default=0),
            "primary": primary}


def main():
    files = ("config/receipt_main.v1.json", "docs/receipt_main_pair_totals_20261204.json",
             "docs/receipt_main_results_20261204.json")
    print(json.dumps(verify(*(json.loads((ROOT / p).read_text(encoding="utf-8")) for p in files)), indent=2))


if __name__ == "__main__":
    main()
