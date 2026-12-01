"""Verify all frozen fits, then compare their common rows with private references."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score

from weldstudy.fixed_corpus_scale import MODELS, PAIR_FILES, cases
from weldstudy.models import FEATURE_DIM
from weldstudy.review_tasks import write_json
from weldstudy.source_survey import read_jsonl
from weldstudy.xml_audit import sha256_file


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_assignments(features, centers, assignments, k):
    if (centers.shape != (k, FEATURE_DIM) or assignments.shape != (len(features),)
            or assignments.dtype.kind not in "iu" or np.any((assignments < 0) | (assignments >= k))):
        raise ValueError("Invalid saved centers or assignments")
    distances = np.square(features[:, None, :] - centers.astype(np.float64)[None, :, :]).sum(axis=2)
    nearest = distances.argmin(axis=1)
    excess = distances[np.arange(len(features)), assignments] - distances.min(axis=1)
    if np.max(excess) > 1e-6:
        raise ValueError("A frozen assignment differs from its nearest center beyond numeric tolerance")
    return int(np.count_nonzero(nearest != assignments)), float(excess.max())


def results_for_pair(folder, recipe, ids):
    size = recipe["cohort_size"]
    common_size = recipe["common_count"]
    result = {}
    checked, near_ties, max_excess = 0, 0, 0.0
    for model in MODELS:
        with np.load(folder / f"{model}_clusters.npz", allow_pickle=False) as own:
            if own["sample_ids"].tolist() != ids[:size]:
                raise ValueError("Own-fit features are not aligned with the sealed training prefix")
            features = own["features"].astype(np.float64)
            if features.shape != (size, FEATURE_DIM) or not np.isfinite(features).all():
                raise ValueError("Invalid saved embeddings")
            np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1, atol=1e-6)
            own_centers = own["centers"]
            own_assignments = own["assignments"]
        with np.load(folder / f"{model}_common.npz", allow_pickle=False) as common:
            if common["sample_ids"].tolist() != ids[:common_size]:
                raise ValueError("Common-fit assignments are not aligned with the same comparison rows")
            common_centers = common["centers"]
            common_assignments = common["assignments"]
        for vectors, centers, assignments in (
            (features, own_centers, own_assignments), (features[:common_size], common_centers, common_assignments),
        ):
            ties, excess = check_assignments(vectors, centers, assignments, recipe["k"])
            checked += len(assignments)
            near_ties += ties
            max_excess = max(max_excess, excess)
        if size == common_size:
            np.testing.assert_array_equal(own_centers, common_centers)
            np.testing.assert_array_equal(own_assignments, common_assignments)
        result[model] = {"common": common_assignments, "own": own_assignments[:common_size]}
    return result, checked, near_ties, max_excess


def ari(labels, assignments):
    return float(adjusted_rand_score(labels, assignments)) if len(set(labels)) >= 2 else None


def difference(first, second):
    return first - second if first is not None and second is not None else None


def score(plan_path, policy_path, work, private):
    target = private / "within_corpus_scale_metrics.json"
    if target.exists():
        raise FileExistsError(target)
    plan = read(plan_path)
    recipes = list(cases(plan))
    seal_path = work / "input_seal.json"
    seal = read(seal_path)
    prepared = read(private / "preparation_summary.json")
    access = read(private / "access_verification.json")
    out = work / "run"
    frozen = read(out / "outputs_frozen.json")
    locks = frozen["locked_inputs"]
    if not (seal["frozen_utc"] < access["checked_utc"] <= frozen["started_utc"] < frozen["frozen_utc"]):
        raise ValueError("The matrix must freeze after registration and verified read isolation")
    if (frozen["study_id"] != plan["study_id"] or locks["plan_sha256"] != sha256_file(plan_path)
            or locks["input_seal_sha256"] != sha256_file(seal_path)
            or locks["input_seal_sha256"] != prepared["input_seal_sha256"]
            or locks["input_seal_sha256"] != access["input_seal_sha256"]
            or locks["matrix_runner_sha256"] != access["runner_sha256"]):
        raise ValueError("Input seal, access evidence and frozen matrix refer to different runs")
    expected = {"matrix_start.json"} | {
        f"{name}/{file}" for name, _ in recipes for file in (*PAIR_FILES, "pair_frozen.json")
    }
    if (set(frozen["files"]) != expected or frozen["paired_runs"] != [name for name, _ in recipes]
            or any(sha256_file(out / file) != digest for file, digest in frozen["files"].items())):
        raise ValueError("The complete registered matrix must be frozen before reading references")
    manifest = work / "view/samples.csv"
    if sha256_file(manifest) != seal["manifest_sha256"]:
        raise ValueError("The ordered image list differs from its frozen digest")
    with manifest.open(encoding="utf-8", newline="") as file:
        ids = [row["sample_id"] for row in csv.DictReader(file)]
    n = plan["common_count"]
    assignments_by_run = {}
    total, ties, max_excess = 0, 0, 0.0
    for name, recipe in recipes:
        result, checked, near_ties, excess = results_for_pair(out / name, recipe, ids)
        assignments_by_run[name] = result
        total += checked
        ties += near_ties
        max_excess = max(max_excess, excess)

    opened = datetime.now(timezone.utc).isoformat()
    reference_path = private / "references.private.jsonl"
    if sha256_file(reference_path) != prepared["reference_sha256"]:
        raise ValueError("Private references differ from the registered cohort")
    records = read_jsonl(reference_path)
    reference = {row["sample_id"]: row["reference_label"] for row in records}
    if len(reference) != len(records) or reference.keys() != set(ids):
        raise ValueError("Reference membership differs from the registered cohort")
    policy = read(policy_path)
    normal = policy["good_reference_label"]
    classes = {normal, *policy["allowed_defect_labels"]}
    if len(classes) != plan["k"] or not set(reference.values()) <= classes:
        raise ValueError("Reference categories differ from the known-K rule")
    labels = [reference[sample] for sample in ids[:n]]
    defects = np.asarray(labels) != normal
    defect_labels = np.asarray(labels)[defects].tolist()
    metrics = {}
    for name, recipe in recipes:
        row = {"seed": recipe["initialization_seed"], "size": recipe["cohort_size"], "fits": {}}
        for fit in ("common", "own"):
            scores = {}
            for model in MODELS:
                assigned = assignments_by_run[name][model][fit]
                scores[model] = {"ari": ari(labels, assigned), "defect_ari": ari(defect_labels, assigned[defects]),
                                 "occupied_clusters_in_comparison_rows": int(np.unique(assigned).size)}
            row["fits"][fit] = {
                **scores, "delta_ari": difference(scores["spatial"]["ari"], scores["baseline"]["ari"]),
                "delta_defect_ari": difference(scores["spatial"]["defect_ari"], scores["baseline"]["defect_ari"]),
            }
        metrics[name] = row
    contrasts = {}
    for repeat in plan["repeats"]:
        seed = repeat["initialization_seed"]
        low, high = [metrics[f"seed{seed}-n{size}"]["fits"] for size in (plan["sizes"][0], plan["sizes"][-1])]
        contrasts[seed] = {fit: {key: difference(low[fit][key], high[fit][key])
                                 for key in ("delta_ari", "delta_defect_ari")} for fit in ("common", "own")}
    write_json(target, {
        "study_id": plan["study_id"], "scope": "same_training_rows_under_both_fits", "reference_opened_utc": opened,
        "outputs_frozen_utc": frozen["frozen_utc"], "common_reference_counts": dict(Counter(labels)),
        "training_reference_counts": {size: dict(Counter(reference[sample] for sample in ids[:size]))
                                      for size in plan["sizes"]},
        "assignment_records_checked": total, "numeric_near_ties": ties, "max_center_distance_excess": max_excess,
        "metrics": metrics, "small_minus_large_delta": contrasts,
    })
    print(json.dumps({"pairs": len(metrics), "assignment_records_checked": total, "numeric_near_ties": ties,
                      "common_reference_counts": dict(Counter(labels))}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("plan-path", "policy-path", "work", "private"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    score(**vars(parser.parse_args()))
