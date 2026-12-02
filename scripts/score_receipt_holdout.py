"""Verify the complete sealed holdout predictions before scoring them against the private references."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import product
import json
from math import isclose
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score

from scripts.compare_fixed_corpus_budgets import contrasts, mean_rows, pair_count_ari, read, require
from weldstudy.masked_data import MaskedArrayDataset
from weldstudy.models import FEATURE_DIM
from weldstudy.source_survey import read_jsonl
from weldstudy.xml_audit import sha256_file


def checked_assignments(features, centers, saved, k):
    """Recompute float64 distances independently, using the first center on a tie."""
    require(centers.shape == (k, features.shape[1]) and np.isfinite(centers).all(), "Invalid training centers")
    require(saved.shape == (len(features),) and saved.dtype.kind in "iu", "Invalid assignment array")
    vectors = features.astype(np.float64)
    distances = np.column_stack([np.square(vectors - center).sum(axis=1) for center in centers])
    nearest = distances.argmin(axis=1)
    np.testing.assert_array_equal(saved, nearest, err_msg="Frozen assignments differ from the nearest training centers")


def checked_ari(reference, predicted):
    if len(set(reference)) < 2:
        return None
    value = float(adjusted_rand_score(reference, predicted))
    require(isclose(value, pair_count_ari(reference, predicted), rel_tol=0, abs_tol=1e-12),
            "Pair-count ARI disagrees with the independent library implementation")
    return value


def component_support(path, ids, allocation):
    groups = {}
    support = []
    for row in read_jsonl(path):
        if row["role"] == "holdout":
            eligible = row["eligible_members"]
            require(eligible and not set(eligible).intersection(groups), "Repeated or empty evaluation component")
            groups.update(dict.fromkeys(eligible, row["anchor"]))
            support.append(len(eligible))
    require(set(groups) == set(ids) and len(set(groups.values())) == len(support) == allocation["holdout_components"]
            and len(groups) == allocation["holdout_contents"], "Evaluation membership differs from the role ledger")
    return groups, dict(sorted(Counter(support).items()))


def score_matrix(plan, assignments, labels, normal):
    sizes, budgets, seeds, fits = (plan[k] for k in ("sizes", "updates", "seeds", "fits"))
    masks = {"ari": np.ones(len(labels), dtype=bool), "defect_ari": labels != normal}
    cells, per_seed, means, contrast_means = [], [], [], []
    differences = {}
    defined_values = 0
    for fit, (metric, mask) in product(fits, masks.items()):
        fit_cells, fit_contrasts = [], []
        for seed in seeds:
            deltas = {}
            for size, updates in product(sizes, budgets):
                row = {"size": size, "updates": updates, "seed": seed, "fit": fit, "metric": metric}
                for model in plan["models"]:
                    scores = assignments[updates, size, seed, model, fit]
                    row[model] = checked_ari(labels[mask], scores[mask])
                    defined_values += row[model] is not None
                row["delta"] = None if row["baseline"] is None else row["spatial"] - row["baseline"]
                deltas[size, updates] = row["delta"]
                fit_cells.append(row)
            key = {"seed": seed, "fit": fit, "metric": metric}
            # All models share the same score population. Undefined support applies to the whole metric.
            if next(iter(deltas.values())) is None:
                values = {k: None for k in contrasts(dict.fromkeys(deltas, 0.0), sizes, budgets)}
            else:
                values = contrasts(deltas, sizes, budgets)
            fit_contrasts.append({**key, **values})
            if fit == plan["primary_fit"] and metric == "ari":
                a, b = values["small_minus_large_short"], values["small_minus_large_long"]
                differences[seed] = None if a is None else bool(a > 0 and b < 0)
        cells.extend(fit_cells)
        per_seed.extend(fit_contrasts)
        if fit_cells[0]["baseline"] is None:
            means.extend({k: v for k, v in row.items() if k != "seed"} for row in fit_cells if row["seed"] == seeds[0])
            contrast_means.append({k: v for k, v in fit_contrasts[0].items() if k != "seed"})
        else:
            means.extend(mean_rows(fit_cells, ("size", "updates", "fit", "metric")))
            contrast_means.extend(mean_rows(fit_contrasts, ("fit", "metric")))
    return {"cells": cells, "cell_means": means, "paired_contrasts": per_seed, "contrast_means": contrast_means,
            "development_order_repeated_on_common_all": differences, "ari_values_independently_recomputed": defined_values}


def score(plan_path, work, evidence, policy, short_work, long_work):
    target = evidence / "metrics.json"
    if target.exists():
        raise FileExistsError(target)
    prep = evidence / "prepared"
    seal_path, registry_path = work / "input_seal.json", evidence / "registration.json"
    bundle_path, access_path = work / "models/bundle.json", evidence / "access_verification.json"
    matrix_path = work / "run/outputs_frozen.json"
    plan, seal, register, bundle, access, frozen = map(read, (plan_path, seal_path, registry_path, bundle_path,
                                                              access_path, matrix_path))
    allocation = read(prep / "allocation.json")
    locks = frozen["locked_inputs"]
    require(plan["study_id"] == frozen["study_id"] == register["study_id"], "Freeze belongs to another protocol")
    checksums = {"plan_sha256": plan_path, "registration_sha256": registry_path, "bundle_sha256": bundle_path,
                 "access_sha256": access_path, "input_seal_sha256": seal_path}
    require(all(locks[k] == sha256_file(p) for k, p in checksums.items()), "A prediction input differs from the freeze")
    require(seal["plan_sha256"] == register["plan_sha256"] == allocation["plan_sha256"] == locks["plan_sha256"]
            and seal["registration_sha256"] == allocation["registration_sha256"] == locks["registration_sha256"]
            and allocation["input_seal_sha256"] == locks["input_seal_sha256"]
            and locks["runner_sha256"] == access["runner_sha256"], "Input, allocation and inference bindings differ")
    require(locks["policy_sha256"] == access["policy_sha256"] == sha256_file(evidence / "inference_profile.sb")
            and access["network_bind_denied"] and access["device"] == plan["device"]
            and access["readonly_inputs"] == access["allowed_reads"] == 6
            and set(access["denied_reads"]) == {"source_tiff", "source_xml", "reference_table", "registration",
                                                "full_candidate_manifest", "development_array", "training_archive"},
            "Read and write isolation evidence differs from the sealed process")
    require(bundle["parents"] == register["parents"] and bundle["registration_sha256"] == locks["registration_sha256"],
            "Staged model bundle belongs to a different registration")
    require(register["inputs_sha256"]["policy"] == sha256_file(policy), "Reference policy changed after registration")
    times = [datetime.fromisoformat(value) for value in (register["registered_utc"], seal["frozen_utc"],
             access["checked_utc"], frozen["started_utc"], frozen["frozen_utc"])]
    require(all(a < b for a, b in zip(times, times[1:])), "Invalid allocation or inference event order")
    matrices = {}
    for updates, parent_path in zip(plan["updates"], (short_work, long_work), strict=True):
        study = plan["source_studies"][str(updates)]
        parent_matrix = parent_path / "run/outputs_frozen.json"
        prior = register["parents"][study]
        require(sha256_file(parent_matrix) == prior["matrix_sha256"], "Source matrix differs from registration")
        original = read(parent_matrix)
        require(original["study_id"] == study and original["frozen_utc"] == prior["frozen_utc"]
                and datetime.fromisoformat(prior["frozen_utc"]) < times[0], "Source models must precede registration")
        matrices[updates] = (parent_path / "run", original["files"])

    view = work / "view"
    rows = MaskedArrayDataset(view).samples
    ids = [r["sample_id"] for r in rows]
    require(ids == sorted(ids) and sha256_file(view / "samples.csv") == seal["manifest_sha256"]
            and {r["sample_id"]: sha256_file(view / r["array_file"]) for r in rows} == seal["array_sha256"],
            "Holdout array contents or order changed")
    group_path = prep / "component_roles.private.jsonl"
    require(sha256_file(group_path) == seal["component_ledger_sha256"] == allocation["component_ledger_sha256"],
            "Component ledger differs from the frozen allocation")
    groups, size_histogram = component_support(group_path, ids, allocation)
    id_set = set(ids)
    trials = list(product(plan["updates"], plan["sizes"], plan["seeds"], plan["models"]))
    predicted = {}
    names = [f"u{u}-n{n}-s{s}-{m}" for u, n, s, m in trials]
    require(set(frozen["files"]) == {k + ".npz" for k in names}, "Incomplete prediction matrix")
    require(frozen["images"] == len(ids) == seal["count"], "Frozen output count differs from the manifest")
    require(read(work / "run/start.json") == {"locked_inputs": locks, "started_utc": frozen["started_utc"]},
            "Inference start record differs from its freeze")
    for name, (u, n, s, model) in zip(names, trials, strict=True):
        parent, old_hashes = matrices[u]
        pair = f"seed{s}-n{n}/{model}"
        filename = name + ".npz"
        result_path = work / "run" / filename
        receipt = read(work / "run/receipts" / (name + ".json"))
        require(sha256_file(result_path) == frozen["files"][filename] == receipt["prediction_sha256"]
                and receipt["locked_inputs"] == locks
                and receipt["evaluation_input_sha256"] == frozen["evaluation_input_sha256"],
                "Prediction or evaluation-input trace differs from the freeze")
        for suffix in (".pt", ".centers.npz"):
            staged = name + suffix
            digest = sha256_file(work / "models" / staged)
            require(bundle["files"][staged] == digest, "A staged inference input changed")
            if suffix == ".pt":
                require(digest == old_hashes[pair + suffix], "Checkpoint differs from its training matrix")
        with np.load(result_path, allow_pickle=False) as output, np.load(
                work / "models" / (name + ".centers.npz"), allow_pickle=False) as staged:
            require(output["sample_ids"].tolist() == ids, "Model did not score the same ordered image IDs")
            features = output["features"]
            require(features.shape == (len(ids), FEATURE_DIM) and np.isfinite(features).all()
                    and np.allclose(np.linalg.norm(features, axis=1), 1, rtol=0, atol=1e-5),
                    "Expected normalized held-out image embeddings")
            for fit in plan["fits"]:
                suffix = "_common.npz" if fit == "common" else "_clusters.npz"
                src = parent / (pair + suffix)
                require(sha256_file(src) == old_hashes[pair + suffix], "Frozen train-side assignment file changed")
                with np.load(src, allow_pickle=False) as original:
                    require(id_set.isdisjoint(original["sample_ids"].tolist()), "Holdout overlaps the training fit")
                    centers = original["centers"]
                np.testing.assert_array_equal(staged[fit], centers, err_msg="Staged centers differ from training")
                assigned = output[fit]
                checked_assignments(features, centers, assigned, plan["k"])
                predicted[u, n, s, model, fit] = assigned

    opened = datetime.now(timezone.utc)
    require(opened > times[-1], "Scoring must follow complete prediction freeze")
    reference_path = prep / "references.private.jsonl"
    require(sha256_file(reference_path) == seal["reference_sha256"] == allocation["reference_sha256"],
            "References changed since input freeze")
    refs = read_jsonl(reference_path)
    mapped = {r["sample_id"]: r["reference_label"] for r in refs}
    require(mapped.keys() == id_set and len(refs) == len(ids), "Reference membership differs")
    labels = np.asarray([mapped[x] for x in ids])
    taxonomy = read(policy)
    normal = taxonomy["good_reference_label"]
    classes = [normal, *taxonomy["allowed_defect_labels"]]
    require(len(set(classes)) == plan["k"] and set(labels) <= set(classes), "Reference outside registered classes")
    support = Counter(labels)
    label_groups = defaultdict(set)
    for sid, label in mapped.items():
        label_groups[label].add(groups[sid])
    result = {
        "study_id": plan["study_id"], "reference_opened_utc": opened.isoformat(), "frozen_utc": frozen["frozen_utc"],
        "outputs_frozen_sha256": sha256_file(matrix_path), "input_seal_sha256": locks["input_seal_sha256"],
        "reference_sha256": seal["reference_sha256"], "sample_count": len(ids), "defect_count": int((labels != normal).sum()),
        "reference_counts": {label: support[label] for label in classes},
        "relation_component_count": allocation["holdout_components"], "component_sizes": size_histogram,
        "relation_components_by_reference": {label: len(label_groups[label]) for label in classes},
        "verified_checkpoints": len(trials), "verified_center_sets": len(predicted),
        "assignment_records_checked": len(ids) * len(predicted),
        **score_matrix(plan, predicted, labels, normal),
    }
    with target.open("x", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("sample_count", "defect_count", "relation_component_count",
                     "assignment_records_checked", "ari_values_independently_recomputed")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan-path", "work", "evidence", "policy", "short-work", "long-work"):
        parser.add_argument("--" + name, type=Path, required=True)
    score(**vars(parser.parse_args()))
