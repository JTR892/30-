"""Recompute development metrics from aggregate reference-by-cluster CSV counts."""

import argparse
from collections import Counter, defaultdict
import csv
from math import comb, fsum, log
from pathlib import Path

from verify_receipt_main_counts import pair_score


GROUP = ("scope", "fold", "seed", "arm", "subset")


def metrics(cells):
    """Score one nonempty contingency table without recovering image-level records."""
    reference_support = Counter()
    predicted_support = Counter()
    for (reference, predicted), count in cells.items():
        reference_support[reference] += count
        predicted_support[predicted] += count

    samples = sum(cells.values())
    total = comb(samples, 2)
    reference_pairs = sum(comb(total_in_class, 2) for total_in_class in reference_support.values())
    cluster_pairs = sum(comb(total_in_cluster, 2) for total_in_cluster in predicted_support.values())
    joint_pairs = sum(comb(count, 2) for count in cells.values())
    pair_counts = dict(total_pairs=total, reference_pairs=reference_pairs,
                       cluster_pairs=cluster_pairs, joint_pairs=joint_pairs)
    singleton_partitions = samples > 1 and reference_pairs == cluster_pairs == 0
    ari = 1 if singleton_partitions else pair_score(pair_counts, list(reference_support.values()))

    information = fsum(
        count / samples * log(count * samples / (reference_support[ref] * predicted_support[pred]))
        for (ref, pred), count in cells.items()
    )
    sum_entropies = fsum(
        -(count / samples) * log(count / samples)
        for support in (reference_support, predicted_support) for count in support.values()
    )
    between_pairs = total - reference_pairs
    return dict(
        n=samples,
        **pair_counts,
        ari=float(ari) if ari is not None else None,
        nmi=max(0.0, 2 * information / sum_entropies) if ari is not None else None,
        same_class_cocluster=joint_pairs / reference_pairs if reference_pairs else None,
        other_class_cocluster=(cluster_pairs - joint_pairs) / between_pairs if between_pairs else None,
        occupied_clusters=len(predicted_support),
        largest_cluster_fraction=max(predicted_support.values()) / samples,
    )


def read_tables(path):
    tables = defaultdict(Counter)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            group = tuple(row[field] for field in GROUP)
            count = int(row["count"])
            if count <= 0:
                raise ValueError("Use only nonzero contingency cells")
            cell = row["reference_cluster"], row["predicted_cluster"]
            tables[group][cell] += count
    return [dict(zip(GROUP, group), **metrics(cells)) for group, cells in sorted(tables.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contingency", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = read_tables(args.contingency)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
