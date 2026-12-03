"""Class-pair co-clustering rates for the registered FC-P05 development panel."""

from collections import defaultdict
from fractions import Fraction
from itertools import combinations_with_replacement, product

import numpy as np


def rank_pair_rates(rows, rank_key):
    """Use exact ratios for ties and retain protocol class order within a tie."""
    def rate(row):
        trials = row["pairs_per_run"] * row["runs"]
        return Fraction(row["summed_same_cluster_pairs"], trials) if trials else None

    ordered = sorted(rows, key=lambda row: (rate(row) is None, -(rate(row) or 0)))
    ranked = []
    previous, rank = None, None
    for position, row in enumerate(ordered, start=1):
        value = rate(row)
        if value is None:
            rank = None
        elif value != previous:
            rank = position
        ranked.append({**row, rank_key: rank})
        previous = value
    return ranked


def pair_hit_counts(vector, class_rows, pairs, k):
    """Count unordered same-cluster image pairs for each specified class pair."""
    hist = np.array([np.bincount(vector[indices].astype(np.intp), minlength=k) for indices in class_rows])
    shared = hist @ hist.T
    return [int((shared[a, a] - len(class_rows[a])) // 2 if a == b else shared[a, b]) for a, b in pairs]


def development_pair_report(labels, assignments, defect_classes, *, normal_label="无缺陷"):
    """Compute within-class and cross-class rates for 24 trained models under both fits.

    Keys of assignments are (updates, size, seed, model, fit). All vectors use the
    order of labels. Per-run counts use unordered distinct image pairs. Cell
    means weight three seeds equally. The ranking weights all 24 common fits
    equally. It compares pairs of reference classes within these training rows.
    """
    labels = np.asarray(labels)
    classes = tuple(defect_classes)
    if len(classes) != 8 or len(set(classes)) != 8 or normal_label in classes:
        raise ValueError("Supply eight distinct defect classes and a separate no-defect reference")
    if labels.shape != (512,) or not set(labels) <= {*classes, normal_label}:
        raise ValueError("Expected 512 aligned reference labels in the registered taxonomy")
    conditions = product((128, 512), (512, 2048), (17, 42, 101), ("baseline", "spatial"), ("common", "own"))
    expected = list(conditions)
    if assignments.keys() != set(expected):
        raise ValueError("Expected the complete registered matrix of 48 assignment vectors")

    class_rows = [np.flatnonzero(labels == name) for name in classes]
    counts = [len(indices) for indices in class_rows]
    pairs = list(combinations_with_replacement(range(len(classes)), 2))
    pair_info = {}
    for a, b in pairs:
        trials = counts[a] * (counts[a] - 1) // 2 if a == b else counts[a] * counts[b]
        pair_info[a, b] = {"class_a": classes[a], "class_b": classes[b], "n_a": counts[a], "n_b": counts[b],
                           "pairs_per_run": trials, "both_support_at_least_5": min(counts[a], counts[b]) >= 5}

    def average(pair, hits, **context):
        total = sum(hits)
        trials = len(hits) * pair_info[pair]["pairs_per_run"]
        return {**context, **pair_info[pair], "runs": len(hits), "summed_same_cluster_pairs": total,
                "mean_rate": total / trials if trials else None}

    runs = []
    cell_hits, common_hits = defaultdict(list), defaultdict(list)
    for updates, size, seed, model, fit in expected:
        vector = np.asarray(assignments[updates, size, seed, model, fit])
        if vector.shape != labels.shape or vector.dtype.kind not in "iu" or np.any((vector < 0) | (vector >= 9)):
            raise ValueError("Each reference row needs a frozen integer assignment in [0, 8]")
        context = {"updates": updates, "size": size, "seed": seed, "model": model, "fit": fit}
        for (a, b), hits in zip(pairs, pair_hit_counts(vector, class_rows, pairs, 9), strict=True):
            trials = pair_info[a, b]["pairs_per_run"]
            runs.append({**context, **pair_info[a, b], "same_cluster_pairs": hits,
                         "rate": hits / trials if trials else None})
            cell_hits[updates, size, model, fit, (a, b)].append(hits)
            if fit == "common":
                common_hits[a, b].append(hits)

    means = [average(pair, hits, updates=u, size=size, model=model, fit=fit)
             for (u, size, model, fit, pair), hits in cell_hits.items()]
    cross = rank_pair_rates([average((a, b), common_hits[a, b]) for a, b in pairs if a != b], "rank")
    supported = rank_pair_rates([row for row in cross if row["both_support_at_least_5"]], "supported_rank")
    within = [average((a, a), common_hits[a, a]) for a in range(len(classes))]
    return {"class_counts": dict(zip(classes, counts)), "per_run": runs, "cell_means": means,
            "common_cross_ranking": cross, "common_cross_ranking_min5": supported, "common_within": within}
