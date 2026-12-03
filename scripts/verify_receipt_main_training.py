"""Recheck terminal models, paired training traces and train-side fits without references."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from scripts.score_fixed_corpus_scale import results_for_pair
from weldstudy.fixed_corpus_scale import MODELS, PAIR_FILES, cases
from weldstudy.receipt_holdout import now, publish_json, read
from weldstudy.xml_audit import sha256_file


def verify(plan_path, work, private):
    plan = read(plan_path)
    train = work / "train"
    run = train / "run"
    matrix_path = run / "outputs_frozen.json"
    matrix, access = read(matrix_path), read(private / "training_access.json")
    recipes = list(cases(plan))
    lock = matrix["locked_inputs"]
    if (matrix["study_id"] != plan["study_id"]
            or not access["checked_utc"] <= matrix["started_utc"] < matrix["frozen_utc"]
            or not sha256_file(plan_path) == lock["plan_sha256"] == access["plan_sha256"]
            or not sha256_file(train / "input_seal.json") == lock["input_seal_sha256"] == access["input_seal_sha256"]
            or lock["matrix_runner_sha256"] != access["software_sha256"]["fixed_corpus_scale"]
            or lock["pair_runner_sha256"] != access["software_sha256"]["fixed_corpus_pilot"]
            or matrix["paired_runs"] != [name for name, _ in recipes]):
        raise ValueError("Training matrix differs from the registered inputs and software")
    expected = {"matrix_start.json"} | {f"{name}/{f}" for name, _ in recipes for f in (*PAIR_FILES, "pair_frozen.json")}
    if (expected != matrix["files"].keys()
            or any(sha256_file(run / name) != digest for name, digest in matrix["files"].items())):
        raise ValueError("Training artifacts differ from the matrix freeze")
    with (train / "view/samples.csv").open(encoding="utf-8", newline="") as stream:
        ids = [row["sample_id"] for row in csv.DictReader(stream)]
    assignments, ties, max_excess = 0, 0, 0.0
    update_count, exposure_count, batches = 0, 0, 0
    for name, recipe in recipes:
        directory = run / name
        steps, size = recipe["updates"], recipe["cohort_size"]
        proof, trace = read(directory / "pair_frozen.json"), read(directory / "pair_summary.json")
        if (proof["recipe"] != recipe or proof["locked_inputs"] != lock
                or any(proof["files"][f] != matrix["files"][f"{name}/{f}"] for f in PAIR_FILES)
                or len(trace["same_batch_digests"]) != steps):
            raise ValueError("Pair recipe, output hashes or batch trace differs from the matrix")
        batches += steps
        per_image = steps * recipe["batch_size"] // size
        for arm in MODELS:
            row = trace["runs"][arm]
            state = torch.load(directory / f"{arm}.pt", map_location="cpu", weights_only=True)
            if (state["final_step"] != steps or state["plan"] != recipe or not state["model"]
                    or not all(torch.isfinite(t).all().item() for t in state["model"].values())
                    or row["updates"] != steps or len(row["losses"]) != steps or not np.isfinite(row["losses"]).all()
                    or not row["finite_gradients_last_step"] or row["unique_images_in_updates"] != size
                    or row["per_image_exposures"] != [per_image] * size
                    or row["image_exposures"] != steps * recipe["batch_size"]):
                raise ValueError("Terminal model, loss trace or image exposure differs from its registered run")
            update_count += row["updates"]
            exposure_count += row["image_exposures"]
        _, checked, near_ties, excess = results_for_pair(directory, recipe, ids)
        assignments += checked
        ties += near_ties
        max_excess = max(max_excess, excess)
    report = {"study_id": plan["study_id"], "checked_utc": now(), "matrix_sha256": sha256_file(matrix_path),
              "pairs": len(recipes), "models": 2 * len(recipes), "optimizer_updates": update_count,
              "image_exposures": exposure_count, "paired_batch_digests": batches,
              "train_side_assignments_verified": assignments, "numeric_near_ties": ties,
              "maximum_squared_distance_excess": max_excess, "matrix_frozen_utc": matrix["frozen_utc"]}
    publish_json(private / "training_verification.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan-path", "work", "private"):
        parser.add_argument("--" + key, required=True, type=Path)
    print(verify(**vars(parser.parse_args())))
