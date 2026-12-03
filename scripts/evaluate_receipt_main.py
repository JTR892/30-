"""Apply all frozen RC-M01 encoders on the isolated final view and then score the frozen predictions."""

import argparse
from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
import subprocess
import sys

import numpy as np

from scripts.run_fixed_corpus_isolated import profile_entry
from scripts.run_receipt_holdout import PROBE, stage
from scripts.score_receipt_holdout import checked_ari, checked_assignments
from weldstudy import augment, features, masked_data, models, receipt_holdout as engine
from weldstudy.receipt_holdout import cases, now, publish_json, read
from weldstudy.xml_audit import sha256_file


def stable_json(path, payload):
    """Keep the original input binding or resume with identical contents."""
    if path.exists():
        if read(path) != payload:
            raise ValueError(f"Previously sealed {path.name} differs")
    else:
        publish_json(path, payload)


def prediction_plan(plan):
    return {"study_id": plan["study_id"], "updates": [plan["updates"]], "sizes": plan["sizes"],
            "seeds": [r["initialization_seed"] for r in plan["repeats"]], "models": plan["models"],
            "fits": ["common", "own"], "source_studies": {str(plan["updates"]): plan["study_id"]},
            "k": plan["k"], "device": plan["device"]}


def model_binding(plan_path, work):
    plan = read(plan_path)
    matrix_path = work / "train/run/outputs_frozen.json"
    parent = read(matrix_path)
    inference = prediction_plan(plan)
    expected = {f"seed{s}-n{n}" for s, n in product(inference["seeds"], inference["sizes"])}
    if (parent["study_id"] != plan["study_id"] or set(parent["paired_runs"]) != expected
            or parent["locked_inputs"]["plan_sha256"] != sha256_file(plan_path)
            or parent["locked_inputs"]["input_seal_sha256"] != sha256_file(work / "train/input_seal.json")):
        raise ValueError("Complete terminal model matrix must match the registered training allocation")
    return {"matrix_sha256": sha256_file(matrix_path), "frozen_utc": parent["frozen_utc"],
            "plan_sha256": sha256_file(plan_path), "input_seal_sha256": parent["locked_inputs"]["input_seal_sha256"]}


def checked_allocation(plan_path, work, allocation_path):
    allocation = read(allocation_path)
    if (allocation["plan_sha256"] != sha256_file(plan_path)
            or any(allocation["input_seal_sha256"][role] != sha256_file(work / role / "input_seal.json")
                   for role in ("train", "calibration", "final"))):
        raise ValueError("Role view differs from the sealed allocation")
    return allocation


def launch(plan_path, work, evidence, reference_path, allocation_path):
    repo = Path.cwd().resolve()
    inference = prediction_plan(read(plan_path))
    plan_sha = sha256_file(plan_path)
    binding = model_binding(plan_path, work)
    checked_allocation(plan_path, work, allocation_path)
    final = work / "final"
    original_seal = final / "input_seal.json"
    seal = read(original_seal)
    if seal["study_id"] != inference["study_id"] or seal["plan_sha256"] != plan_sha:
        raise ValueError("Final view differs from registered protocol")
    site = final / "inference"
    site.mkdir(exist_ok=True)
    output = site / "run"
    output.mkdir(exist_ok=True)
    recipe = site / "evaluation_recipe.json"
    stable_json(recipe, inference)
    new_seal = site / "input_seal.json"
    stable_json(new_seal, {**seal, "plan_sha256": sha256_file(recipe), "source_plan_sha256": plan_sha,
                           "source_seal_sha256": sha256_file(original_seal)})
    view = final / "view"
    if not (site / "view").exists():
        (site / "view").symlink_to(view, target_is_directory=True)
    if (site / "view").resolve() != view.resolve():
        raise ValueError("Final inference view changed")
    handoff = evidence / "evaluation_handoff.json"
    stamp = read(handoff)["registered_utc"] if handoff.exists() else now()
    handoff_data = {"registered_utc": stamp, "parents": {inference["study_id"]: binding}, "plan_sha256": plan_sha,
                    "final_seal_sha256": sha256_file(original_seal), "allocation_sha256": sha256_file(allocation_path)}
    stable_json(handoff, handoff_data)
    staged = site / "models"
    stage(inference, handoff, {inference["study_id"]: work / "train"}, staged)
    readable = [repo / ".venv", repo / "src", view, site]
    source = Path(read(repo / "config/paths.local.json")["dataset_root"]).resolve()
    allowed = " ".join(profile_entry("subpath", p) for p in readable)
    raw = profile_entry("subpath", source)
    policy = evidence / "final_inference.sb"
    policy.write_text("\n".join(["(version 1)", "(allow default)", "(deny network*)",
        f'(deny file-read* {raw} (require-all {profile_entry("subpath", repo)} (require-not (require-any {allowed}))))',
        f'(deny file-write* {raw} (require-all {profile_entry("subpath", repo)} (require-not {profile_entry("subpath", output)})))'])+"\n")
    prefix = ["/usr/bin/sandbox-exec", "-f", str(policy), sys.executable, "-B"]
    first_key = next(cases(inference))[0]
    inputs = [view / "samples.csv", next((view / "arrays").glob("*.npy")), recipe, new_seal,
              staged / (first_key+".pt"), staged / (first_key+".centers.npz")]
    excluded = {"private_reference": reference_path, "training_manifest": work / "train/view/samples.csv",
                "calibration_manifest": work / "calibration/view/samples.csv", "originals": source,
                "allocation": allocation_path, "historical_results": repo / "docs/receipt_holdout_common_ari_20261202.json"}
    if not all(p.exists() for p in excluded.values()):
        raise ValueError("Isolation probes require existing targets")
    proof = subprocess.run([*prefix, "-c", PROBE, json.dumps([[str(p) for p in inputs],
        {k: str(p) for k, p in excluded.items()}, [str(p) for p in inputs], inference["device"]])],
        cwd=repo / "src", capture_output=True, text=True, check=True)
    access = evidence / "final_inference_access.json"
    locks = {"plan_sha256": sha256_file(recipe), "input_seal_sha256": sha256_file(new_seal),
             "bundle_sha256": sha256_file(staged / "bundle.json"), "registration_sha256": sha256_file(handoff),
             "runner_sha256": sha256_file(Path(engine.__file__)), "launcher_sha256": sha256_file(Path(__file__)),
             "original_plan_sha256": plan_sha, "policy_sha256": sha256_file(policy),
             "dependencies_sha256": {m.__name__: sha256_file(Path(m.__file__)) for m in (augment, features, models, masked_data)}}
    stable_json(access, {**json.loads(proof.stdout), **locks})
    locks["access_sha256"] = sha256_file(access)
    subprocess.run([*prefix, "-m", "weldstudy.receipt_holdout", "--plan-path", str(recipe),
                    "--work", str(site), "--locked-inputs", json.dumps(locks)], cwd=repo / "src", check=True)


def verified_predictions(plan_path, work, evidence, allocation_path):
    """Verify model identity, original training centers and every nearest-center assignment before unlocking references."""
    inference = prediction_plan(read(plan_path))
    site = work / "final/inference"
    output = site / "run"
    frozen = read(output / "outputs_frozen.json")
    handoff = read(evidence / "evaluation_handoff.json")
    access_path = evidence / "final_inference_access.json"
    access = read(access_path)
    binding = model_binding(plan_path, work)
    locks = frozen["locked_inputs"]
    parent = read(work / "train/run/outputs_frozen.json")
    bundle = read(site / "models/bundle.json")
    if (frozen["study_id"] != inference["study_id"] or handoff["parents"] != {inference["study_id"]: binding}
            or handoff["parents"] != bundle["parents"]
            or handoff["allocation_sha256"] != sha256_file(allocation_path)
            or handoff["final_seal_sha256"] != sha256_file(work / "final/input_seal.json")
            or handoff["plan_sha256"] != sha256_file(plan_path) or locks["original_plan_sha256"] != handoff["plan_sha256"]
            or locks["plan_sha256"] != sha256_file(site / "evaluation_recipe.json")
            or read(site / "evaluation_recipe.json") != inference
            or locks["input_seal_sha256"] != sha256_file(site / "input_seal.json")
            or read(site / "input_seal.json")["source_seal_sha256"] != handoff["final_seal_sha256"]
            or locks["registration_sha256"] != sha256_file(evidence / "evaluation_handoff.json")
            or locks["bundle_sha256"] != sha256_file(site / "models/bundle.json")
            or locks["access_sha256"] != sha256_file(access_path)
            or any(locks[k] != value for k, value in access.items() if k in locks)
            or locks["policy_sha256"] != sha256_file(evidence / "final_inference.sb")
            or not access["network_bind_denied"] or len(access["denied_reads"]) != 6
            or not binding["frozen_utc"] < handoff["registered_utc"] <= frozen["started_utc"] <= frozen["frozen_utc"]):
        raise ValueError("Final prediction matrix or its frozen input binding has changed")
    if set(frozen["files"]) != {key+".npz" for key, *_ in cases(inference)}:
        raise ValueError("All registered predictions must freeze before scoring")
    ids = manifest_ids(work, "final")
    assigned = {}
    for key, _, n, s, arm in cases(inference):
        name = key+".npz"
        path = output / name
        row_receipt = read(output / "receipts" / (key+".json"))
        if (sha256_file(path) != frozen["files"][name] or row_receipt["locked_inputs"] != locks
                or row_receipt["prediction_sha256"] != frozen["files"][name]
                or row_receipt["evaluation_input_sha256"] != frozen["evaluation_input_sha256"]):
            raise ValueError("Prediction archive or evaluation order differs from freeze")
        ckpt = f"seed{s}-n{n}/{arm}.pt"
        if sha256_file(site / "models" / (key+".pt")) != parent["files"][ckpt]:
            raise ValueError("Evaluated checkpoint differs from training")
        with np.load(path, allow_pickle=False) as values:
            if (values["sample_ids"].tolist() != ids or values["features"].shape != (len(ids), models.FEATURE_DIM)
                    or not np.isfinite(values["features"]).all()):
                raise ValueError("Unexpected final sample identity or feature vector")
            vectors = values["features"]
            for fit, suffix in (("common", "common"), ("own", "clusters")):
                name = f"seed{s}-n{n}/{arm}_{suffix}.npz"
                train = work / "train/run" / name
                if sha256_file(train) != parent["files"][name]:
                    raise ValueError("Original fitted centers changed")
                with np.load(train, allow_pickle=False) as original:
                    if not set(original["sample_ids"].tolist()).isdisjoint(ids):
                        raise ValueError("Final content appears in center fitting")
                    y = values[fit]
                    checked_assignments(vectors, original["centers"], y, inference["k"])
                    assigned[n, s, arm, fit] = y
    return ids, assigned, frozen


def manifest_ids(work, role):
    manifest = work / role / "view/samples.csv"
    seal = read(work / role / "input_seal.json")
    if sha256_file(manifest) != seal["manifest_sha256"]:
        raise ValueError("Role manifest changed")
    with manifest.open(encoding="utf-8", newline="") as stream:
        ids = [r["sample_id"] for r in csv.DictReader(stream)]
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated image ID within a role")
    return ids


def group_scores(plan, assigned, labels, good):
    specs = prediction_plan(plan)
    rows, means, interactions = [], [], []
    for fit, metric in product(specs["fits"], ("ari", "defect_ari")):
        mask = np.ones(len(labels), dtype=bool) if metric == "ari" else labels != good
        by_size = {}
        for size in specs["sizes"]:
            seeds = {}
            for seed in specs["seeds"]:
                values = {arm: checked_ari(labels[mask], assigned[size, seed, arm, fit][mask]) for arm in specs["models"]}
                values["delta"] = None if values["baseline"] is None else values["spatial"] - values["baseline"]
                rows.append(dict(size=size, seed=seed, fit=fit, metric=metric, **values))
                seeds[seed] = values
            means.append(dict(size=size, fit=fit, metric=metric,
                **{k: fmean([r[k] for r in seeds.values()]) if seeds[specs["seeds"][0]][k] is not None else None
                   for k in ("baseline", "spatial", "delta")}))
            by_size[size] = seeds
        first, last = specs["sizes"][0], specs["sizes"][-1]
        differences = [None if by_size[last][s]["delta"] is None else by_size[last][s]["delta"] - by_size[first][s]["delta"]
                       for s in specs["seeds"]]
        interactions.append(dict(fit=fit, metric=metric,
            by_seed=[{"seed": s, "delta_large_minus_small": d} for s, d in zip(specs["seeds"], differences)],
            mean=None if None in differences else fmean(differences)))
    primary = next(r for r in means if r["size"] == specs["sizes"][-1] and r["fit"] == "common" and r["metric"] == "defect_ari")
    return {"primary": primary, "cells": rows, "cell_means": means, "size_interactions": interactions}


def score(plan_path, work, evidence, reference_path, allocation_path, historical_registration, public_output):
    plan = read(plan_path)
    sealed = evidence / "final_score"
    if sealed.exists():
        result, receipt = read(sealed / "aggregate.json"), read(sealed / "receipt.json")
        if (sha256_file(sealed / "aggregate.json") != receipt["aggregate_sha256"]
                or sha256_file(work / "final/inference/run/outputs_frozen.json") != receipt["prediction_freeze_sha256"]):
            raise ValueError("Archived final score binding has changed")
        stable_json(public_output, result)
        return
    if public_output.exists():
        raise FileExistsError(public_output)
    allocation = checked_allocation(plan_path, work, allocation_path)
    final, assigned, frozen = verified_predictions(plan_path, work, evidence, allocation_path)
    scopes = {role: manifest_ids(work, role) for role in ("train", "calibration", "final")}
    required = set().union(*scopes.values())
    if len(required) != sum(map(len, scopes.values())) or final != scopes["final"]:
        raise ValueError("Overlapping or misaligned final evaluation")
    # Only this process opens the pre-existing private reference after verification of all predictions.
    opened = now()
    if opened <= frozen["frozen_utc"]:
        raise ValueError("References may open only after final predictions")
    expected_reference = read(historical_registration)["inputs_sha256"]["content_groups"]
    if not sha256_file(reference_path) == expected_reference == allocation["reference_ledger_sha256"]:
        raise ValueError("Original screened reference inventory has changed")
    taxonomy = read(Path("config/selection_policy.v0.6.draft.json"))
    good = taxonomy["good_reference_label"]
    classes = [good, *taxonomy["allowed_defect_labels"]]
    mapped = {}
    with reference_path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            sid = r["sample_id"]
            if sid in required:
                if (sid in mapped or not r["eligible_candidate"] or r["xml_variant_difference"]
                        or r["reference_label"] not in classes):
                    raise ValueError("Ambiguous reference or unexpected eligibility in frozen allocation")
                mapped[sid] = r["reference_label"]
    if set(mapped) != required:
        raise ValueError("Missing reference for an allocated content")
    support = {}
    for key, ids in [(f"train_{n}", scopes["train"][:n]) for n in plan["sizes"]] + list(scopes.items())[1:]:
        counter = Counter(mapped[i] for i in ids)
        support[key] = {label: counter[label] for label in classes}
    labels = np.asarray([mapped[s] for s in final])
    result = {"study_id": plan["study_id"], "sample_count": len(final), "defect_count": int((labels != good).sum()),
              "reference_counts": support, **group_scores(plan, assigned, labels, good)}
    with TemporaryDirectory(dir=evidence) as tmp:
        stage_dir = Path(tmp) / "score"
        stage_dir.mkdir()
        publish_json(stage_dir / "aggregate.json", result)
        publish_json(stage_dir / "receipt.json", {
            "prediction_freeze_sha256": sha256_file(work / "final/inference/run/outputs_frozen.json"),
            "reference_opened_utc": opened, "reference_sha256": expected_reference, "scored_utc": now(),
            "aggregate_sha256": sha256_file(stage_dir / "aggregate.json"),
            "assignment_records_checked": sum(map(len, assigned.values())), "predictions_frozen_utc": frozen["frozen_utc"]})
        stage_dir.rename(sealed)
    stable_json(public_output, result)
    print(json.dumps(result["primary"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("predict", "score"))
    for name in ("plan_path", "work", "evidence", "reference_path", "allocation_path"):
        p.add_argument("--"+name.replace("_","-"), type=Path, required=True)
    p.add_argument("--historical-registration", type=Path)
    p.add_argument("--public-output", type=Path)
    opts = vars(p.parse_args())
    phase = opts.pop("phase")
    opts = {k: (v.resolve() if v is not None else None) for k,v in opts.items()}
    if phase == "predict":
        opts.pop("historical_registration")
        opts.pop("public_output")
        launch(**opts)
    else:
        if opts["public_output"] is None or opts["historical_registration"] is None:
            p.error("score requires --historical-registration and --public-output")
        score(**opts)
