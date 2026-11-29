"""Freeze and independently score generated feature and cluster outputs."""

import argparse
from collections import Counter
import csv
from functools import lru_cache
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

from weldstudy.evaluation import align_references, cluster_stability, clustering_metrics, representation_geometry
from weldstudy.features import fit_scoped_centers


TOLERANCE = 1e-12
REPLAY_TOLERANCE = 1e-6
CLASS_ORDER = ("good", "a", "b", "c", "d", "e", "f", "g", "h")


def slow_ari(first, second):
    pairs = list(combinations(zip(first, second), 2))
    first_positive = sum(a == b for (a, _), (b, _) in pairs)
    second_positive = sum(a == b for (_, a), (_, b) in pairs)
    agreement = sum(a == b and c == d for (a, c), (b, d) in pairs)
    # Multiply through by the number of pairs to keep the contingency arithmetic integral.
    expected_scaled = first_positive * second_positive
    numerator = 2 * (agreement * len(pairs) - expected_scaled)
    denominator = (first_positive + second_positive) * len(pairs) - 2 * expected_scaled
    return numerator / denominator if denominator else 1.0


def slow_information(reference, assignments):
    n = len(reference)
    classes, clusters = Counter(reference), Counter(assignments)
    index = Counter(zip(reference, assignments))
    mi = math.fsum(hits / n * math.log(n * hits / (classes[label] * clusters[cluster]))
                   for (label, cluster), hits in index.items())
    mean_entropy = -math.fsum(count / n * math.log(count / n)
                              for count in (*classes.values(), *clusters.values())) / 2
    expected = 0.0
    for first in classes.values():
        for second in clusters.values():
            for hits in range(max(1, first + second - n), min(first, second) + 1):
                p = math.comb(first, hits) * math.comb(n - first, second - hits) / math.comb(n, second)
                expected += p * hits / n * math.log(n * hits / (first * second))
    return (mi - expected) / (mean_entropy - expected), mi / mean_entropy


def slow_matching(reference, assignments):
    observed = Counter(zip(assignments, reference))

    @lru_cache(maxsize=None)
    def match(remaining):
        if not remaining:
            return 0, ()
        cluster = len(CLASS_ORDER) - len(remaining)
        candidates = []
        for index in remaining:
            matches, later = match(tuple(i for i in remaining if i != index))
            candidates.append((matches + observed[cluster, CLASS_ORDER[index]], (index,) + later))
        return min(candidates, key=lambda item: (-item[0], item[1]))

    _, mapped = match(tuple(range(len(CLASS_ORDER))))
    return [CLASS_ORDER[i] for i in mapped]


def squared_distance(first, second):
    return math.fsum((float(a) - float(b))**2 for a, b in zip(first, second))


def slow_geometry(features, reference, source_groups):
    pairs = list(combinations(range(len(reference)), 2))
    distances = {(i, j): squared_distance(features[i], features[j]) for i, j in pairs}
    supports = {c: [i for i, label in enumerate(reference) if label == c] for c in CLASS_ORDER}
    within, centroids = [], []
    for indices in supports.values():
        if len(indices) >= 2:
            within.append(math.fsum(distances[p] for p in combinations(indices, 2)) / math.comb(len(indices), 2))
        if indices:
            centroids.append([math.fsum(float(features[i, d]) for i in indices) / len(indices)
                              for d in range(features.shape[1])])
    purity = {c: [] for c in CLASS_ORDER}
    available = []
    for i, label in enumerate(reference):
        distances_from_i = sorted((distances[tuple(sorted((i, j)))], j)
                                  for j, group in enumerate(source_groups) if group != source_groups[i])[:10]
        available.append(len(distances_from_i))
        if distances_from_i:
            purity[label].append(sum(reference[j] == label for _, j in distances_from_i) / len(distances_from_i))
    class_purity = [math.fsum(rates) / len(rates) for rates in purity.values() if rates]
    between = [squared_distance(a, b) for a, b in combinations(centroids, 2)]
    w = math.fsum(within) / len(within)
    b = math.fsum(between) / len(between)
    return {"within": w, "between": b, "between_over_within": b / w,
            "knn_purity": math.fsum(class_purity) / len(class_purity), "knn_neighbors_available": available}


def check_scores(reference, assignments, actual, check):
    matching = slow_matching(reference, assignments)
    if actual["cluster_to_class"] != matching:
        raise AssertionError("Independent matching differs")
    ami, nmi = slow_information(reference, assignments)
    check("ami", ami, actual["overall"]["ami"])
    check("nmi", nmi, actual["overall"]["nmi"])
    for scope in ("overall", "defect_subset"):
        observed = actual[scope]
        rows = [(ref, cluster) for ref, cluster in zip(reference, assignments) if scope == "overall" or ref != "good"]
        refs, clusters = zip(*rows)
        check(f"{scope}.ari", slow_ari(refs, clusters), observed["ari"])
        counts = Counter((ref, matching[cluster]) for ref, cluster in rows)
        confusion = [[counts[a, b] for b in CLASS_ORDER] for a in CLASS_ORDER]
        if confusion != observed["matched_confusion"]:
            raise AssertionError("Independent confusion differs")
        f1s = []
        for index, label in enumerate(CLASS_ORDER):
            n_ref = refs.count(label)
            n_pred = sum(matching[cluster] == label for cluster in clusters)
            f1 = 2 * counts[label, label] / (n_ref + n_pred) if n_ref else None
            check(f"{scope}.{label}.f1", f1, observed["f1"][index])
            if n_ref:
                f1s.append(f1)
        check(f"{scope}.macro_f1", math.fsum(f1s) / len(f1s), observed["macro_f1"])


def verify(run, out, previous):
    report = json.loads((run / "summary.json").read_text())
    if report["fixture"] != "generated_uint16":
        raise ValueError("This trial uses generated arrays")
    out.mkdir(parents=True)
    comparisons = []
    replay = {}
    with (run / "evaluation_fixture/samples.csv").open(newline="", encoding="utf-8") as file:
        eval_ids = np.asarray([row["sample_id"] for row in csv.DictReader(file)])
    if previous:
        old = json.loads((previous / "summary.json").read_text())
        for field in ("fixture", "device", "settings", "transform", "shared_batch_indices", "torch", "torchvision", "numpy",
                      "python", "scikit_learn", "torch_threads"):
            if old[field] != report[field]:
                raise AssertionError(f"Different replay field {field}")
        for fixture in ("training_fixture", "evaluation_fixture"):
            with (run / fixture / "samples.csv").open(newline="", encoding="utf-8") as file:
                records = list(csv.DictReader(file))
            with (previous / fixture / "samples.csv").open(newline="", encoding="utf-8") as file:
                if list(csv.DictReader(file)) != records:
                    raise AssertionError("Synthetic replay manifest differs")
            for record in records:
                relative = fixture / Path(record["array_file"])
                if (run / relative).read_bytes() != (previous / relative).read_bytes():
                    raise AssertionError("Synthetic replay image differs")

    for model in report["runs"]:
        with np.load(run / f"{model}_features.npz", allow_pickle=False) as arrays:
            frozen = dict(arrays)
        np.testing.assert_array_equal(frozen.setdefault("evaluation_ids", eval_ids), eval_ids)
        if previous:
            replay[model] = {}
            with np.load(previous / f"{model}_features.npz", allow_pickle=False) as arrays:
                for key, first in arrays.items():
                    second = frozen[key]
                    if key.endswith("_assignments") or key == "evaluation_ids":
                        np.testing.assert_array_equal(first, second)
                        replay[model][key] = 0.0
                    else:
                        np.testing.assert_allclose(first, second, rtol=0, atol=REPLAY_TOLERANCE)
                        replay[model][key] = float(np.abs(first - second).max())
            first = np.asarray(old["runs"][model]["losses"])
            second = np.asarray(report["runs"][model]["losses"])
            np.testing.assert_allclose(first, second, rtol=0, atol=REPLAY_TOLERANCE)
            replay[model]["losses"] = float(np.abs(first - second).max())

        features = frozen["evaluation_features"]
        for seed in range(1, 5):
            fits = fit_scoped_centers(frozen["train_features"], report["settings"]["common_count"], seed=seed)
            for scope, fit in fits.items():
                frozen[f"{scope}_assignments_{seed}"] = fit.predict(features)
                frozen[f"{scope}_centers_{seed}"] = fit.cluster_centers_
        # Reference rows are generated only after every prediction file is written.
        np.savez(out / f"{model}_frozen.npz", **frozen)

    aggregate = {}
    for model in report["runs"]:
        def check(field, expected, observed):
            if expected is None or observed is None:
                if expected is not observed:
                    raise AssertionError(f"NA mismatch for {field}")
                difference = None
            else:
                difference = abs(expected - observed)
                if not difference <= TOLERANCE:
                    raise AssertionError(f"Mismatch for {model}.{field}: {expected} vs {observed}")
            comparisons.append({"model": model, "field": field, "expected": expected,
                                "observed": observed, "abs_difference": difference})

        with np.load(out / f"{model}_frozen.npz", allow_pickle=False) as arrays:
            frozen = dict(arrays)
        ids = frozen["evaluation_ids"].tolist()
        pattern = ("good", "good", "a", "b", "a", "good", "a", "b", "good", "c", "b", "good")
        synthetic_reference = {sample: (pattern[i], f"generated-source-{i // 2}")
                               for i, sample in reversed(list(enumerate(ids)))}
        reference, source_groups = align_references(ids, synthetic_reference)
        features = frozen["evaluation_features"]
        geometry = representation_geometry(features, reference, source_groups, class_order=CLASS_ORDER)
        independent_geometry = slow_geometry(features, reference, source_groups)
        for field in ("within", "between", "between_over_within", "knn_purity"):
            check(f"geometry.{field}", independent_geometry[field], geometry[field])
        if independent_geometry["knn_neighbors_available"] != geometry["knn_neighbors_available"]:
            raise AssertionError("Independent neighbor coverage differs")
        aggregate[model] = {"geometry": geometry, "fits": {}}
        for scope in ("Sr", "S25"):
            assignments = {}
            for seed in range(5):
                suffix = f"_{seed}" if seed else ""
                centers = frozen[f"{scope}_centers{suffix}"]
                assignments[seed] = frozen[f"{scope}_assignments{suffix}"]
                predicted = [min(range(len(centers)), key=lambda j: squared_distance(row, centers[j]))
                             for row in features]
                np.testing.assert_array_equal(assignments[seed], predicted)
            scores = clustering_metrics(reference, assignments[0], class_order=CLASS_ORDER, normal_class="good")
            check_scores(reference, assignments[0], scores, lambda field, x, y: check(f"{scope}.{field}", x, y))
            stability = cluster_stability(assignments)
            for item in stability:
                a, b = item["seeds"]
                check(f"{scope}.stability.{a}.{b}", slow_ari(assignments[a], assignments[b]), item["ari"])
            aggregate[model]["fits"][scope] = {"metrics": scores, "stability": stability}
    numeric = [row["abs_difference"] for row in comparisons if row["abs_difference"] is not None]
    result = {"fixture": report["fixture"], "device": report["device"], "tolerance": TOLERANCE,
              "numeric_checks": len(numeric), "na_checks": len(comparisons) - len(numeric),
              "max_abs_difference": max(numeric), "replay_tolerance": REPLAY_TOLERANCE, "replay_max_diff": replay,
              "assignments_independently_checked": len(ids) * len(report["runs"]) * 2 * 5,
              "models": aggregate}
    (out / "comparison_rows.json").write_text(json.dumps(comparisons, indent=2, allow_nan=False) + "\n")
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    result = verify(args.run, args.out, args.previous)
    print(json.dumps({k: v for k, v in result.items() if k != "models"}, indent=2))


if __name__ == "__main__":
    main()
