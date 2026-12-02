"""Evaluate frozen development assignments under nested changes in the no-defect reference count."""

from collections import defaultdict
from hashlib import sha256
from itertools import product
from statistics import fmean

import numpy as np
from sklearn.metrics import adjusted_rand_score


NORMAL_COUNTS = (0, 52, 156, 184, 356)
SEEDS = (17, 42, 101)
SIZES = (512, 2048)
BUDGETS = (128, 512)
MODELS = ("baseline", "spatial")
FITS = ("common", "own")
REPLICATES = 32
SAMPLING_SEED = 2026120305
CELL_VALUES = ("baseline", "spatial", "delta")
CONTRASTS = ("small_minus_large_short", "small_minus_large_long", "change_in_small_minus_large",
             "small_short_minus_large_long_equal_exposure")


def nested_rows(ids, labels, normal_label, rep):
    """Return the selected indices in the original row order at each registered count."""
    defects = np.flatnonzero(labels != normal_label).tolist()
    normals = np.flatnonzero(labels == normal_label).tolist()

    def rank(index):
        sid = ids[index]
        return sha256(f"{SAMPLING_SEED}:{rep}:{sid}".encode("utf-8")).digest(), sid

    ordered = sorted(normals, key=rank)
    return {n: np.asarray(sorted(defects + ordered[:n]), dtype=np.int64) for n in NORMAL_COUNTS}


def summarize(rows, group_by, values, *, spread=False):
    """Keep the averaging unit explicit by grouping on the specified keys."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in group_by)].append(row)
    output = []
    for group, members in groups.items():
        result = dict(zip(group_by, group))
        for field in values:
            numbers = [m[field] for m in members]
            result[field] = fmean(numbers)
            if spread:
                result[field + "_min"] = min(numbers)
                result[field + "_max"] = max(numbers)
                result[field + "_negative"] = sum(v < 0 for v in numbers)
                result[field + "_zero"] = sum(v == 0 for v in numbers)
                result[field + "_positive"] = sum(v > 0 for v in numbers)
        output.append(result)
    return output


def analyze_composition(ids, labels, assignments, *, normal_label):
    """Analyze one aligned 512-row development panel across the 24 registered encoders and both fits.

    Assignment keys are (updates, size, initialization seed, model, fit). Integer cluster labels
    remain fixed for every subsample. Seed means weight the 32 draws equally. The across-seed
    contrast range and sign counts refer to the 32 within-draw means of the three paired seeds.
    """
    ids = list(ids)
    labels = np.asarray(labels)
    if (len(ids) != 512 or len(ids) != len(set(ids)) or labels.shape != (len(ids),)
            or np.count_nonzero(labels == normal_label) != NORMAL_COUNTS[-1]
            or len(set(labels[labels != normal_label])) < 2):
        raise ValueError("Expected 512 distinct aligned rows, including 356 no-defect rows and multiple defect types")
    expected = set(product(BUDGETS, SIZES, SEEDS, MODELS, FITS))
    if assignments.keys() != expected:
        raise ValueError("Need every registered frozen model and fit")
    arrays = {key: np.asarray(vector) for key, vector in assignments.items()}
    for vector in arrays.values():
        if vector.shape != labels.shape or vector.dtype.kind not in "iu" or np.any((vector < 0) | (vector >= 9)):
            raise ValueError("Each assignment vector must contain one valid frozen cluster index per row")

    cells, contrasts, digests = [], [], []
    # The full and defect-only endpoints reuse exactly the same rows in every replicate.
    endpoints = {}
    for rep in range(REPLICATES):
        for n, ix in nested_rows(ids, labels, normal_label, rep).items():
            selected_ids = "".join(f"{ids[i]}\n" for i in ix).encode("utf-8")
            context = {"rep": rep, "normal_count": n}
            digests.append({**context, "ordered_ids_sha256": sha256(selected_ids).hexdigest()})
            if n in endpoints:
                scores = endpoints[n]
            else:
                target = labels[ix]
                scores = {key: float(adjusted_rand_score(target, values[ix])) for key, values in arrays.items()}
                if n in (0, NORMAL_COUNTS[-1]):
                    endpoints[n] = scores
            for seed, fit in product(SEEDS, FITS):
                delta = {}
                for u, size in product(BUDGETS, SIZES):
                    baseline = scores[u, size, seed, "baseline", fit]
                    spatial = scores[u, size, seed, "spatial", fit]
                    delta[u, size] = spatial - baseline
                    cells.append({**context, "size": size, "updates": u, "seed": seed, "fit": fit,
                                  "baseline": baseline, "spatial": spatial, "delta": delta[u, size]})
                short = delta[128, 512] - delta[128, 2048]
                long = delta[512, 512] - delta[512, 2048]
                contrasts.append({**context, "seed": seed, "fit": fit, "small_minus_large_short": short,
                                  "small_minus_large_long": long, "change_in_small_minus_large": long - short,
                                  "small_short_minus_large_long_equal_exposure": delta[128, 512] - delta[512, 2048]})

    cell_key = ("normal_count", "size", "updates", "fit")
    seed_cells = summarize(cells, (*cell_key, "seed"), CELL_VALUES)
    rep_means = summarize(contrasts, ("normal_count", "fit", "rep"), CONTRASTS)
    # The registered comparison subtracts the interaction on the full development panel from
    # the interaction on 156 defects plus 184 normals, keeping seed, fit and draw matched.
    full = {(r["rep"], r["seed"], r["fit"]): r["change_in_small_minus_large"]
            for r in contrasts if r["normal_count"] == NORMAL_COUNTS[-1]}
    shifts = [{"rep": r["rep"], "seed": r["seed"], "fit": r["fit"],
               "interaction_shift": r["change_in_small_minus_large"] - full[r["rep"], r["seed"], r["fit"]]}
              for r in contrasts if r["normal_count"] == 184]
    draw_shifts = summarize(shifts, ("rep", "fit"), ("interaction_shift",))
    return {
        "shift_184_minus_356": {"seed_draws": shifts, "draw_means": draw_shifts,
                                "seed_means": summarize(shifts, ("seed", "fit"), ("interaction_shift",), spread=True),
                                "means": summarize(draw_shifts, ("fit",), ("interaction_shift",), spread=True)},
        "normal_counts": list(NORMAL_COUNTS), "defect_count": len(ids) - NORMAL_COUNTS[-1],
        "resampling_replicates": REPLICATES, "subset_digests": digests, "replicates": cells,
        "seed_cells": seed_cells, "cell_means": summarize(seed_cells, cell_key, CELL_VALUES),
        "replicate_contrasts": contrasts, "replicate_mean_contrasts": rep_means,
        "seed_contrasts": summarize(contrasts, ("normal_count", "fit", "seed"), CONTRASTS, spread=True),
        "contrast_means": summarize(rep_means, ("normal_count", "fit"), CONTRASTS, spread=True),
    }
