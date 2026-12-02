"""Recompute the paired size-by-budget contrasts on frozen, shared training rows."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from math import comb, isclose
from pathlib import Path
from statistics import fmean

import numpy as np
from scipy.spatial.distance import cdist
import torch

from weldstudy.fixed_corpus_scale import MODELS, PAIR_FILES, cases
from weldstudy.masked_data import MaskedArrayDataset
from weldstudy.models import FEATURE_DIM
from weldstudy.source_survey import read_jsonl
from weldstudy.xml_audit import sha256_file


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pair_count_ari(labels, assignments):
    """Use unordered matching-pair counts, independent of the production scorer."""
    if len(set(labels)) < 2:
        raise ValueError("The comparison requires at least two reference categories")
    total = comb(len(labels), 2)
    ref = sum(comb(n, 2) for n in Counter(labels).values())
    pred = sum(comb(n, 2) for n in Counter(assignments).values())
    joint = sum(comb(n, 2) for n in Counter(zip(labels, assignments, strict=True)).values())
    denominator = total * (ref + pred) - 2 * ref * pred
    return 2 * (total * joint - ref * pred) / denominator if denominator else 1.0


def inspect_matrix(plan_path, work, private):
    plan = read(plan_path)
    out = work / "run"
    seal = read(work / "input_seal.json")
    freeze = read(out / "outputs_frozen.json")
    locks = freeze["locked_inputs"]
    prep = read(private / "preparation_summary.json")
    access = read(private / "access_verification.json")
    scores = read(private / "within_corpus_scale_metrics.json")
    require(all(item["study_id"] == plan["study_id"] for item in (seal, freeze, prep, scores)),
            "Matrix, scoring and preparation must name the same study")
    require(seal["plan_sha256"] == access["plan_sha256"] == locks["plan_sha256"] == sha256_file(plan_path),
            "Plan digest mismatch")
    require(prep["input_seal_sha256"] == access["input_seal_sha256"] == locks["input_seal_sha256"]
            == sha256_file(work / "input_seal.json"), "Input seal digest mismatch")
    require(locks["matrix_runner_sha256"] == access["runner_sha256"]
            and access["policy_sha256"] == sha256_file(private / "learning_profile.sb"),
            "Isolation evidence differs from the sealed run")
    require(access["allowed_manifest_and_array"] and access["device_probe"] == plan["device"]
            and set(access["denied_reads"]) == {"source_tiff", "source_xml", "private_references",
                                               "full_candidate_manifest", "outside_cohort_array"},
            "Missing read isolation evidence")
    require(freeze["frozen_utc"] == scores["outputs_frozen_utc"], "Scoring used another freeze")
    times = [datetime.fromisoformat(value) for value in
             (seal["frozen_utc"], access["checked_utc"], freeze["started_utc"], freeze["frozen_utc"],
              scores["reference_opened_utc"])]
    require(all(a < b for a, b in zip(times, times[1:])), "Invalid supervision/learning event sequence")
    recipes = dict(cases(plan))
    require(list(recipes) == freeze["paired_runs"] and recipes.keys() == scores["metrics"].keys(),
            "Training or score matrix incomplete")
    files = {"matrix_start.json"} | {
        f"{name}/{file}" for name in recipes for file in (*PAIR_FILES, "pair_frozen.json")
    }
    require(files == freeze["files"].keys(), "Frozen file set differs from plan")
    for name in files:
        require(sha256_file(out / name) == freeze["files"][name], f"Frozen file changed: {name}")
    require(read(out / "matrix_start.json") == {"started_utc": freeze["started_utc"], "locked_inputs": locks},
            "Matrix start record mismatch")
    for name, recipe in recipes.items():
        pair = read(out / name / "pair_frozen.json")
        require(pair["recipe"] == recipe and pair["locked_inputs"] == locks
                and times[2] < datetime.fromisoformat(pair["frozen_utc"]) < times[3]
                and pair["files"] == {f: freeze["files"][f"{name}/{f}"] for f in PAIR_FILES},
                f"Pair freeze mismatch: {name}")

    view = work / "view"
    manifest = view / "samples.csv"
    require(sha256_file(manifest) == seal["manifest_sha256"], "Image order changed")
    rows = MaskedArrayDataset(view).samples
    array_digests = {r["sample_id"]: sha256_file(view / r["array_file"]) for r in rows}
    require(len(array_digests) == plan["cohort_size"] and array_digests == seal["array_sha256"],
            "Image cohort changed")
    return plan, seal, freeze, prep, scores, list(array_digests)


def inspect_arm(folder, model, recipe, ids, summary):
    size, updates, budget = recipe["cohort_size"], recipe["updates"], recipe["batch_size"]
    exposures = updates * budget // size
    trace = summary["runs"][model]
    require(trace["unique_images_in_updates"] == size and trace["updates"] == updates
            and trace["image_exposures"] == updates * budget and trace["per_image_exposures"] == [exposures] * size
            and len(trace["losses"]) == updates and np.isfinite(trace["losses"]).all()
            and trace["finite_gradients_last_step"], "Training trace differs from the registered budget")
    if model == "spatial":
        require(np.isfinite(trace["spatial_last_gradient_norm"]) and trace["spatial_last_gradient_norm"] > 0,
                "Missing spatial gradient")
    checkpoint = torch.load(folder / f"{model}.pt", map_location="cpu", weights_only=True)
    require(checkpoint["final_step"] == updates and checkpoint["plan"] == recipe
            and all(torch.isfinite(v).all().item() for v in checkpoint["model"].values()),
            "Checkpoint differs from the terminal recipe or contains nonfinite state")
    output = {}
    with np.load(folder / f"{model}_clusters.npz", allow_pickle=False) as own:
        features = own["features"]
        require(own["sample_ids"].tolist() == ids[:size] and features.shape == (size, FEATURE_DIM)
                and np.isfinite(features).all(), "Own-fit rows or embeddings differ from the recipe")
        output["own"] = (own["centers"], own["assignments"])
    n = recipe["common_count"]
    with np.load(folder / f"{model}_common.npz", allow_pickle=False) as common:
        require(common["sample_ids"].tolist() == ids[:n], "Common-fit row order differs")
        output["common"] = (common["centers"], common["assignments"])
    if size == n:
        for a, b in zip(output["own"], output["common"]):
            np.testing.assert_array_equal(a, b)

    results = {}
    mismatch = 0
    for fit, (centers, saved) in output.items():
        count = size if fit == "own" else n
        require(centers.shape == (recipe["k"], FEATURE_DIM) and np.isfinite(centers).all()
                and saved.shape == (count,) and saved.dtype.kind in "iu"
                and np.all((0 <= saved) & (saved < recipe["k"])), "Invalid centers or assignments")
        distances = cdist(features[:count], centers, "sqeuclidean")
        nearest = distances.argmin(axis=1)
        excess = distances[np.arange(count), saved] - distances[np.arange(count), nearest]
        require(excess.max() <= 1e-6, "Assignments conflict with nearest frozen centers")
        mismatch += np.count_nonzero(saved != nearest)
        results[fit] = saved[:n]
    return results, size + n, int(mismatch)


def contrasts(deltas, sizes, budgets):
    s, l = sizes
    u, v = budgets
    short = deltas[s, u] - deltas[l, u]
    long = deltas[s, v] - deltas[l, v]
    return {"small_minus_large_short": short, "small_minus_large_long": long,
            "change_in_small_minus_large": long - short,
            "small_short_minus_large_long_equal_exposure": deltas[s, u] - deltas[l, v],
            "long_minus_short_small": deltas[s, v] - deltas[s, u],
            "long_minus_short_large": deltas[l, v] - deltas[l, u]}


def mean_rows(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    return [{**dict(zip(fields, group)), **{key: fmean(row[key] for row in values)
                                            for key in values[0] if key not in (*fields, "seed")}}
            for group, values in groups.items()]


def compare(short_plan, long_plan, short_work, long_work, short_private, long_private, registration, policy, output):
    torch.set_num_threads(2)
    specs = [(short_plan, short_work, short_private), (long_plan, long_work, long_private)]
    matrices = [inspect_matrix(*paths) for paths in specs]
    prior_plan, plan = [m[0] for m in matrices]
    reuse = plan["reused_conditions"]
    sizes, budgets = tuple(plan["sizes"]), (prior_plan["updates"], plan["updates"])
    require(reuse == {"study_id": prior_plan["study_id"], "sizes": list(sizes), "updates": budgets[0]}
            and len(sizes) == 2 and set(sizes) <= set(prior_plan["sizes"]) and budgets[0] < budgets[1]
            and sizes[1] * budgets[0] == sizes[0] * budgets[1], "Invalid equal-exposure comparison")
    for key in prior_plan.keys() - {"study_id", "purpose", "sizes", "updates"}:
        require(plan[key] == prior_plan[key], f"Shared plan setting differs: {key}")
    first, second = matrices
    for key in ("manifest_sha256", "array_sha256", "prior_manifest_sha256"):
        require(first[1][key] == second[1][key], f"Sealed cohorts differ: {key}")
    require(first[5] == second[5], "Cohorts differ")
    for key in ("matrix_runner_sha256", "pair_runner_sha256"):
        require(first[2]["locked_inputs"][key] == second[2]["locked_inputs"][key], "Runner changed across budgets")
    for key in ("device", "python", "torch", "torchvision", "numpy", "sklearn"):
        require(first[2][key] == second[2][key], f"Execution environment changed: {key}")

    register = read(registration)
    bound = {"plan_sha256": long_plan, "original_plan_sha256": short_plan,
             "original_matrix_sha256": short_work / "run/outputs_frozen.json",
             "original_input_seal_sha256": short_work / "input_seal.json",
             "original_metrics_sha256": short_private / "within_corpus_scale_metrics.json"}
    for key, path in bound.items():
        require(register[key] == sha256_file(path), f"Registration mismatch: {key}")
    require(datetime.fromisoformat(first[4]["reference_opened_utc"]) <
            datetime.fromisoformat(register["registered_utc"]) < datetime.fromisoformat(second[1]["frozen_utc"]),
            "The crossover was not registered between the two studies")
    reference_hash = register["original_reference_sha256"]
    for matrix, private in zip(matrices, (short_private, long_private)):
        require(reference_hash == matrix[3]["reference_sha256"] == sha256_file(private / "references.private.jsonl"),
                "Reference version differs")
    refs = read_jsonl(long_private / "references.private.jsonl")
    labels_by_id = {r["sample_id"]: r["reference_label"] for r in refs}
    ids = first[5]
    require(len(refs) == len(ids) and set(ids) == labels_by_id.keys(), "Reference membership differs")
    selection = read(policy)
    classes = {selection["good_reference_label"], *selection["allowed_defect_labels"]}
    require(len(classes) == plan["k"] and set(labels_by_id.values()) <= classes, "Reference taxonomy differs")
    labels = np.array([labels_by_id[sid] for sid in ids[:plan["common_count"]]])
    defect_rows = labels != selection["good_reference_label"]

    cells, comparison = [], []
    scores = {}
    digests = {}
    prefix_losses = {}
    prefix_loss_differences = []
    counts = Counter()
    for matrix, work in zip(matrices, (short_work, long_work)):
        recipe_plan, _, _, _, original, _ = matrix
        updates = recipe_plan["updates"]
        require(Counter(labels) == original["common_reference_counts"], "Common reference counts differ")
        for name, recipe in cases(recipe_plan):
            size, seed = recipe["cohort_size"], recipe["initialization_seed"]
            if size not in sizes:
                continue
            folder = work / "run" / name
            summary = read(folder / "pair_summary.json")
            exposure = updates * recipe["batch_size"] // size
            require(summary["run_id"] == name and summary["array_reads_by_row"] == [2 * (exposure + 1)] * size,
                    "Array reads differ from training and embedding extraction")
            batch_keys = summary["same_batch_digests"]
            require(len(batch_keys) == updates, "Missing batch evidence")
            if updates == budgets[0]:
                digests[size, seed] = batch_keys
            else:
                require(batch_keys[:budgets[0]] == digests[size, seed], "Training batch or augmentation stream changed")
                counts["batch_digests_matched_across_budgets"] += budgets[0]
            arm_outputs = {}
            for model in MODELS:
                arm_outputs[model], checked, ties = inspect_arm(folder, model, recipe, ids, summary)
                losses = summary["runs"][model]["losses"][:budgets[0]]
                if updates == budgets[0]:
                    prefix_losses[size, seed, model] = losses
                else:
                    deviations = np.abs(np.asarray(losses) - prefix_losses[size, seed, model])
                    prefix_loss_differences.append(float(deviations.max()))
                counts["checkpoints_verified"] += 1
                counts["assignment_records_checked"] += checked
                counts["near_tie_assignment_disagreements"] += ties
                counts["optimizer_updates_verified"] += updates
            for fit in ("common", "own"):
                prior = original["metrics"][name]["fits"][fit]
                for metric, mask in (("ari", np.ones(len(labels), dtype=bool)), ("defect_ari", defect_rows)):
                    row = {"size": size, "updates": updates, "seed": seed, "fit": fit, "metric": metric}
                    for model in MODELS:
                        row[model] = pair_count_ari(labels[mask], arm_outputs[model][fit][mask])
                        require(isclose(row[model], prior[model][metric], abs_tol=1e-12, rel_tol=0),
                                f"Independent ARI differs: {name}/{model}/{fit}/{metric}")
                        counts["ari_values_recomputed"] += 1
                    row["delta"] = row["spatial"] - row["baseline"]
                    require(isclose(row["delta"], prior[f"delta_{metric}"], abs_tol=1e-12, rel_tol=0),
                            "Paired effect differs from recorded score")
                    scores[size, updates, seed, fit, metric] = row["delta"]
                    cells.append(row)

    for repeat in plan["repeats"]:
        seed = repeat["initialization_seed"]
        for fit in ("common", "own"):
            for metric in ("ari", "defect_ari"):
                deltas = {(s, u): scores[s, u, seed, fit, metric] for s in sizes for u in budgets}
                comparison.append({"seed": seed, "fit": fit, "metric": metric, **contrasts(deltas, sizes, budgets)})
    counts["max_abs_prefix_loss_difference"] = max(prefix_loss_differences)
    counts["paired_loss_prefixes_compared"] = len(prefix_loss_differences)
    result = {"studies": [p["study_id"] for p in (prior_plan, plan)], "verification": dict(counts),
              "registration_sha256": sha256_file(registration),
              "matrix_sha256": [sha256_file(w / "run/outputs_frozen.json") for w in (short_work, long_work)],
              "common_reference_counts": dict(Counter(labels)), "cells": cells,
              "cell_means": mean_rows(cells, ("size", "updates", "fit", "metric")),
              "paired_contrasts": comparison, "contrast_means": mean_rows(comparison, ("fit", "metric"))}
    with output.open("x", encoding="utf-8") as file:
        file.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["verification"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("short-plan", "long-plan", "short-work", "long-work", "short-private", "long-private",
                 "registration", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--policy", type=Path, default=Path("config/selection_policy.v0.6.draft.json"))
    compare(**vars(parser.parse_args()))
