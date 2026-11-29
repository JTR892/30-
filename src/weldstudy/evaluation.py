"""Reference metrics and geometry for already frozen clustering outputs."""

from collections.abc import Mapping, Sequence
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, normalized_mutual_info_score


def align_references(
    sample_ids: Sequence[str], reference: Mapping[str, tuple[str, str]],
) -> tuple[list[str], list[str]]:
    """Order (class, verified source component) by the frozen output IDs."""
    if len(set(sample_ids)) != len(sample_ids) or set(sample_ids) != set(reference):
        raise ValueError("Frozen IDs and reference IDs must correspond one-to-one")
    return ([reference[sample][0] for sample in sample_ids],
            [reference[sample][1] for sample in sample_ids])


def _class_indices(reference, class_order):
    lookup = {label: index for index, label in enumerate(class_order)}
    if not lookup or len(lookup) != len(class_order):
        raise ValueError("Provide a nonempty class order with unique labels")
    if not set(reference) <= lookup.keys():
        raise ValueError("Reference contains classes outside the declared order")
    return np.array([lookup[label] for label in reference], dtype=np.int64)


def _maximum_matches(counts):
    rows, columns = linear_sum_assignment(counts, maximize=True)
    return int(counts[rows, columns].sum())


def _match_clusters(counts):
    """Choose the lexicographically first optimal full assignment."""
    remaining = list(range(len(counts)))
    best = _maximum_matches(counts)
    mapping = []
    for cluster in range(len(counts)):
        for label in remaining:
            rest = [item for item in remaining if item != label]
            matches = int(counts[cluster, label])
            if matches + _maximum_matches(counts[cluster + 1:, rest]) == best:
                mapping.append(label)
                remaining = rest
                best -= matches
                break
    return np.asarray(mapping, dtype=np.int64)


def _matched_metrics(reference, predicted, k):
    confusion = np.zeros((k, k), dtype=np.int64)
    np.add.at(confusion, (reference, predicted), 1)
    support = confusion.sum(axis=1)
    totals = support + confusion.sum(axis=0)
    f1 = [float(2 * tp / total) if count else None
          for tp, total, count in zip(confusion.diagonal(), totals, support)]
    present = [value for value in f1 if value is not None]
    return {"matched_confusion": confusion.tolist(), "support": support.tolist(), "f1": f1,
            "macro_f1": float(np.mean(present)) if present else None, "macro_f1_class_count": len(present)}


def clustering_metrics(reference, assignments, *, class_order, normal_class):
    """Score one frozen K-cluster assignment on all rows and the defect subset."""
    k = len(class_order)
    labels = _class_indices(reference, class_order)
    clusters = np.asarray(assignments) if len(assignments) else np.empty(0, dtype=np.int64)
    if clusters.shape != labels.shape or clusters.dtype.kind not in "iu" or np.any((clusters < 0) | (clusters >= k)):
        raise ValueError("Provide one integer cluster in the declared range for each reference row")
    if normal_class not in class_order:
        raise ValueError("The no-defect class must be declared in class_order")
    contingency = np.zeros((k, k), dtype=np.int64)
    np.add.at(contingency, (clusters, labels), 1)
    mapping = _match_clusters(contingency)
    predicted = mapping[clusters]
    defects = labels != class_order.index(normal_class)
    overall = _matched_metrics(labels, predicted, k)
    defect = _matched_metrics(labels[defects], predicted[defects], k)
    for result, ref, cluster in ((overall, labels, clusters), (defect, labels[defects], clusters[defects])):
        result["reference_class_count"] = int(np.count_nonzero(result["support"]))
        defined = result["reference_class_count"] >= 2
        result["ari"] = float(adjusted_rand_score(ref, cluster)) if defined else None
    defined = overall["reference_class_count"] >= 2
    overall["ami"] = float(adjusted_mutual_info_score(labels, clusters, average_method="arithmetic")) if defined else None
    overall["nmi"] = float(normalized_mutual_info_score(labels, clusters, average_method="arithmetic")) if defined else None
    return {"class_order": list(class_order), "contingency_cluster_by_class": contingency.tolist(),
            "cluster_to_class": [class_order[i] for i in mapping], "overall": overall, "defect_subset": defect}


def representation_geometry(features, reference, source_groups, *, class_order, k=10):
    """Measure normalized-feature geometry, excluding same-source neighbors."""
    vectors = np.asarray(features, dtype=np.float64)
    labels = _class_indices(reference, class_order)
    if (vectors.ndim != 2 or vectors.shape[0] != len(labels) or vectors.shape[1] == 0
            or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, rtol=0, atol=1e-5)):
        raise ValueError("Provide one finite, unit-normalized feature vector per reference row")
    if len(source_groups) != len(labels) or any(not isinstance(group, str) or not group for group in source_groups):
        raise ValueError("Each evaluation row needs a verified source component")
    if k < 1:
        raise ValueError("k must be positive")
    groups = np.asarray(source_groups)
    within, centroids, support = [], [], []
    for label in range(len(class_order)):
        rows = vectors[labels == label]
        count = len(rows)
        support.append(count)
        if not count:
            within.append(None)
            continue
        center = rows.mean(axis=0)
        centroids.append(center)
        # Sum of unordered pair distances equals n times the centered sum of squares.
        within.append(float(2 * np.sum((rows - center)**2) / (count - 1)) if count >= 2 else None)
    usable_within = [value for value in within if value is not None]
    w = float(np.mean(usable_within)) if usable_within else None
    b = float(pdist(centroids, "sqeuclidean").mean()) if len(centroids) >= 2 else None

    purity = np.full(len(labels), np.nan, dtype=np.float64)
    neighbor_counts = np.zeros(len(labels), dtype=np.int64)
    for start in range(0, len(labels), 128):
        stop = min(start + 128, len(labels))
        distances = cdist(vectors[start:stop], vectors, "sqeuclidean")
        distances[groups[start:stop, None] == groups[None, :]] = np.inf
        # Equal distances prefer the earlier frozen row, independent of reference labels.
        neighbors = np.argsort(distances, axis=1, kind="stable")[:, :k]
        available = np.isfinite(np.take_along_axis(distances, neighbors, axis=1))
        counts = available.sum(axis=1)
        correct = (labels[neighbors] == labels[start:stop, None]) & available
        np.divide(correct.sum(axis=1), counts, out=purity[start:stop], where=counts > 0)
        neighbor_counts[start:stop] = counts
    class_purity, class_purity_support = [], []
    for label in range(len(class_order)):
        values = purity[(labels == label) & (neighbor_counts > 0)]
        class_purity.append(float(values.mean()) if len(values) else None)
        class_purity_support.append(len(values))
    usable_purity = [value for value in class_purity if value is not None]
    return {"class_order": list(class_order), "support": support, "within_by_class": within,
            "within_class_count": len(usable_within), "between_class_count": len(centroids),
            "within": w, "between": b, "between_over_within": b / w if b is not None and w else None,
            "knn_k": k, "knn_neighbors_available": neighbor_counts.tolist(), "knn_by_class": class_purity,
            "knn_support_by_class": class_purity_support,
            "knn_purity": float(np.mean(usable_purity)) if usable_purity else None}


def cluster_stability(assignments_by_seed):
    """Compare fits on the same fixed evaluation rows without reference labels."""
    assignments = {seed: np.asarray(values) for seed, values in assignments_by_seed.items()}
    if len({values.shape for values in assignments.values()}) != 1 or any(
        values.ndim != 1 or values.size == 0 or values.dtype.kind not in "iu" for values in assignments.values()
    ):
        raise ValueError("Stability needs integer assignments on the same nonempty evaluation rows")
    return [{"seeds": [first, second], "ari": float(adjusted_rand_score(assignments[first], assignments[second]))}
            for first, second in combinations(sorted(assignments), 2)]
