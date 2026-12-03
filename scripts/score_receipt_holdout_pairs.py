"""Count same-cluster image pairs on the frozen FC-P04 holdout under the FC-P11 plan."""

import argparse
from collections import Counter
import csv
from fractions import Fraction
from itertools import combinations_with_replacement, product
import json
from math import comb, isclose
from pathlib import Path

import numpy as np

from weldstudy.development_pairs import pair_hit_counts, rank_pair_rates
from weldstudy.xml_audit import sha256_file


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ranks(rows, key):
    ordered = rank_pair_rates(rows, key)
    return {(r["class_a"], r["class_b"]): r[key] for r in ordered}


def summarize(pairs, configs, development_counts, targets):
    """Use the same model denominator for each arm and compare exact ratios for ranking."""
    arm_counts = Counter(c["model"] for c in configs)
    for i, row in enumerate(pairs):
        sums = Counter()
        for config in configs:
            sums[config["model"]] += config["same_cluster_pairs"][i]
        rates = {arm: Fraction(sums[arm], n * row["pairs_per_run"]) for arm, n in arm_counts.items()}
        row.update(runs=len(configs), summed_same_cluster_pairs=sum(sums.values()),
                   mean_rate=sum(sums.values()) / (row["pairs_per_run"] * len(configs)),
                   baseline_rate=float(rates["baseline"]), spatial_rate=float(rates["spatial"]),
                   spatial_minus_baseline=float(rates["spatial"] - rates["baseline"]))
    cross = [r for r in pairs if r["class_a"] != r["class_b"]]
    matched = [r for r in cross if min(development_counts[r[k]] for k in ("class_a", "class_b")) >= 5]
    all_ranks, matched_ranks = ranks(cross, "rank_all"), ranks(matched, "rank_matched")
    for row in pairs:
        key = row["class_a"], row["class_b"]
        row.update(rank_all=all_ranks.get(key), rank_matched=matched_ranks.get(key))
    top = [list(p) for p, rank in matched_ranks.items() if rank <= 3]
    return {"matched_pairs": len(matched), "recovered": sum(p in top for p in targets),
            "boundary_tie": len(top) > 3, "top_pairs": top, "named_pairs": targets}


def ari_from_counts(rows, hits):
    """Reconstruct the adjusted Rand index from all within- and cross-class pair counts."""
    total = sum(r["pairs_per_run"] for r in rows)
    diagonal = [i for i, r in enumerate(rows) if r["class_a"] == r["class_b"]]
    reference = sum(rows[i]["pairs_per_run"] for i in diagonal)
    predicted, joint = sum(hits), sum(hits[i] for i in diagonal)
    denominator = total * (reference + predicted) - 2 * reference * predicted
    return 2 * (total * joint - reference * predicted) / denominator if denominator else 1.0


def score(plan, work, evidence, public_ari, development):
    matrix_path, seal_path = work / "run/outputs_frozen.json", work / "input_seal.json"
    manifest, refs = work / "view/samples.csv", evidence / "prepared/references.private.jsonl"
    matrix, seal, archive = map(read, (matrix_path, seal_path, evidence / "metrics.json"))
    if not (archive["study_id"] == matrix["study_id"] == seal["study_id"] == public_ari["study_id"] == plan["parent"]
            and sha256_file(matrix_path) == archive["outputs_frozen_sha256"]
            and sha256_file(seal_path) == archive["input_seal_sha256"] == matrix["locked_inputs"]["input_seal_sha256"]
            and sha256_file(refs) == archive["reference_sha256"] == seal["reference_sha256"]
            and sha256_file(manifest) == seal["manifest_sha256"]):
        raise ValueError("FC-P04 freeze, order or references differ from the archived evaluation")

    with manifest.open(encoding="utf-8", newline="") as f:
        ids = [r["sample_id"] for r in csv.DictReader(f)]
    with refs.open(encoding="utf-8") as f:
        mapped = {r["sample_id"]: r["reference_label"] for r in map(json.loads, f)}
    if (ids != sorted(set(ids)) or set(ids) != mapped.keys()
            or len(ids) != matrix["images"] or len(ids) != public_ari["sample_count"]):
        raise ValueError("Evaluation membership differs from the FC-P04 image order")

    labels = np.array([mapped[s] for s in ids])
    counts = plan["holdout_reference_counts"]
    counts_all = {**counts, "无缺陷": 1108}
    if (Counter(labels) != counts_all or counts_all != archive["reference_counts"]
            or sum(counts.values()) != public_ari["defect_count"]):
        raise ValueError("Reference supports differ from the registered evaluation")
    dev_counts = plan["development_reference_counts"]
    if development["study_id"] != plan["development_comparator"] or development["class_counts"] != dev_counts:
        raise ValueError("Development comparison cohort differs from FC-P05")
    dev_ranked = rank_pair_rates([r for r in development["common_cross_ranking"] if r["both_support_at_least_5"]],
                                "rank_matched")
    if [[r["class_a"], r["class_b"]] for r in dev_ranked if r["rank_matched"] <= 3] != plan["named_pairs"]:
        raise ValueError("Named comparisons differ from the archived FC-P05 top three")

    classes = list(counts)
    indices = [np.flatnonzero(labels == name) for name in classes]
    positions = list(combinations_with_replacement(range(len(classes)), 2))
    pairs = []
    for a, b in positions:
        n_a, n_b = len(indices[a]), len(indices[b])
        denominator = comb(n_a, 2) if a == b else n_a * n_b
        pairs.append({"class_a": classes[a], "class_b": classes[b], "pairs_per_run": denominator})
    ari = {(r["updates"], r["size"], r["seed"]): r for r in public_ari["cells"]
           if r["metric"] == "defect_ari" and r["fit"] == plan["fit"]}
    grid = list(product(plan["updates"], plan["sizes"], plan["seeds"], plan["models"]))
    expected_files = {f"u{u}-n{n}-s{s}-{m}.npz" for u, n, s, m in grid}
    if expected_files != matrix["files"].keys() or set(ari) != {g[:3] for g in grid}:
        raise ValueError("Configuration grid differs from archived common-fit ARIs or model freeze")

    configs = []
    for u, n, s, model in grid:
        name = f"u{u}-n{n}-s{s}-{model}.npz"
        path = work / "run" / name
        if sha256_file(path) != matrix["files"][name]:
            raise ValueError("Prediction archive differs from FC-P04 freeze")
        with np.load(path, allow_pickle=False) as data:
            y = data[plan["fit"]]
            if (data["sample_ids"].tolist() != ids or y.shape != labels.shape
                    or y.dtype.kind not in "iu" or np.any((y < 0) | (y >= plan["k"]))):
                raise ValueError("Invalid cluster IDs or inconsistent image order")
        hits = pair_hit_counts(y, indices, positions, plan["k"])
        if not isclose(ari_from_counts(pairs, hits), ari[u, n, s][model], rel_tol=0, abs_tol=1e-12):
            raise ValueError("Pair counts do not reproduce the archived defect ARI")
        configs.append({"updates": u, "size": n, "seed": s, "model": model, "same_cluster_pairs": hits})
    primary = summarize(pairs, configs, dev_counts, plan["named_pairs"])
    return {"study_id": plan["study_id"], "fit": plan["fit"], "class_counts": counts, "pairs": pairs,
            "configurations": configs, "primary": primary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="Frozen FC-P04 inference directory")
    parser.add_argument("--evidence", type=Path, required=True, help="FC-P04 evaluation evidence directory")
    parser.add_argument("--plan", type=Path, default=Path("config/receipt_holdout_pairs.v1.json"))
    parser.add_argument("--holdout-ari", type=Path, default=Path("docs/receipt_holdout_common_ari_20261202.json"))
    parser.add_argument("--development", type=Path, default=Path("docs/development_diagnostics_summary_20261203.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = score(read(args.plan), args.work, args.evidence, read(args.holdout_ari), read(args.development))
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
