"""Apply registered terminal encoders and training centers to a sealed receipt view."""

import argparse
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.spatial.distance import cdist
import torch

from .augment import RadiographViews
from .features import extract_features
from .masked_data import MaskedArrayDataset
from .models import FEATURE_DIM, paired_models
from .xml_audit import sha256_file


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def publish_json(path, value):
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)


def cases(plan):
    for updates, size, seed, model in product(plan["updates"], plan["sizes"], plan["seeds"], plan["models"]):
        key = f"u{updates}-n{size}-s{seed}-{model}"
        yield key, updates, size, seed, model


class EvaluationTrace:
    """Digest the actual ordered single-channel inputs before identical channel expansion."""

    def __init__(self, recipe):
        self.transform = RadiographViews(tuple(recipe["image_size"]), 0, 0)
        self.digest = hashlib.sha256()

    def evaluation(self, image):
        batch_row = self.transform.evaluation(image)
        self.digest.update(batch_row[0].contiguous().numpy().tobytes())
        return batch_row


def apply_encoder(key, updates, size, seed, arm, plan, dataset, ids, models, out):
    checkpoint = torch.load(models / f"{key}.pt", map_location="cpu", weights_only=True)
    recipe = checkpoint["plan"]
    if (recipe["study_id"] != plan["source_studies"][str(updates)] or checkpoint["final_step"] != updates
            or recipe["updates"] != updates or recipe["initialization_seed"] != seed or recipe["cohort_size"] != size
            or recipe["k"] != plan["k"] or recipe["device"] != plan["device"]):
        raise ValueError("Checkpoint differs from the requested terminal condition")
    pair = paired_models(attention_at=recipe["attention_at"], hidden_dim=recipe["hidden_dim"],
                         projection_dim=recipe["projection_dim"], initialization_seed=seed)
    model = dict(zip(("baseline", "spatial"), pair))[arm]
    model.load_state_dict(checkpoint["model"], strict=True)
    del pair, checkpoint
    device = torch.device(plan["device"])
    trace = EvaluationTrace(recipe)
    features = extract_features(model.to(device), dataset, trace, range(len(dataset)),
                                batch_size=recipe["batch_size"], device=device)
    if features.shape != (len(ids), FEATURE_DIM) or not np.isfinite(features).all():
        raise ValueError("Unexpected normalized encoder features")
    np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1, atol=1e-6)
    assignments = {}
    with np.load(models / f"{key}.centers.npz", allow_pickle=False) as centers:
        for fit in plan["fits"]:
            frozen = centers[fit]
            if frozen.shape != (plan["k"], FEATURE_DIM) or not np.isfinite(frozen).all():
                raise ValueError("Invalid frozen training centers")
            assignments[fit] = cdist(features, frozen, metric="sqeuclidean").argmin(axis=1)
    target = out / f"{key}.npz"
    with NamedTemporaryFile(dir=out, delete=False) as stream:
        np.savez(stream, sample_ids=ids, features=features, **assignments)
    Path(stream.name).replace(target)
    return {"prediction_sha256": sha256_file(target), "evaluation_input_sha256": trace.digest.hexdigest()}


def run(plan_path, work, locked_inputs):
    plan, seal, bundle = map(read, (plan_path, work / "input_seal.json", work / "models/bundle.json"))
    models, out = work / "models", work / "run"
    if (locked_inputs["runner_sha256"] != sha256_file(Path(__file__))
            or locked_inputs["plan_sha256"] != sha256_file(plan_path)
            or locked_inputs["plan_sha256"] != seal["plan_sha256"]
            or locked_inputs["input_seal_sha256"] != sha256_file(work / "input_seal.json")
            or locked_inputs["bundle_sha256"] != sha256_file(models / "bundle.json")
            or locked_inputs["registration_sha256"] != bundle["registration_sha256"]):
        raise ValueError("Inference inputs do not match their locks")
    dataset = MaskedArrayDataset(work / "view")
    ids = np.asarray([r["sample_id"] for r in dataset.samples])
    if (sha256_file(dataset.root / "samples.csv") != seal["manifest_sha256"]
            or {r["sample_id"]: sha256_file(dataset.root / r["array_file"]) for r in dataset.samples}
            != seal["array_sha256"]):
        raise ValueError("Allocated image contents differ from seal")
    for name, digest in bundle["files"].items():
        if sha256_file(models / name) != digest:
            raise ValueError("Staged model or training centers changed")

    out.mkdir(exist_ok=True)
    receipts = out / "receipts"
    receipts.mkdir(exist_ok=True)
    start = out / "start.json"
    if not start.exists():
        publish_json(start, {"locked_inputs": locked_inputs, "started_utc": now()})
    starting = read(start)
    if starting["locked_inputs"] != locked_inputs:
        raise ValueError("Continue a partial inference matrix only with its frozen inputs")
    sealed = out / "outputs_frozen.json"
    if sealed.exists():
        freeze = read(sealed)
        if (freeze["locked_inputs"] != locked_inputs
                or freeze["files"].keys() != {key + ".npz" for key, *_ in cases(plan)}
                or any(sha256_file(out / name) != digest for name, digest in freeze["files"].items())):
            raise ValueError("Existing prediction freeze differs from its records")
        return
    torch.set_num_threads(2)
    files = {}
    input_traces = set()
    for case in cases(plan):
        key = case[0]
        receipt = receipts / f"{key}.json"
        if not receipt.exists():
            case_proof = apply_encoder(*case, plan, dataset, ids, models, out)
            publish_json(receipt, {**case_proof, "locked_inputs": locked_inputs})
        proof = read(receipt)
        name = key + ".npz"
        if proof["locked_inputs"] != locked_inputs or sha256_file(out / name) != proof["prediction_sha256"]:
            raise ValueError(f"Saved prediction differs from its receipt: {key}")
        input_traces.add(proof["evaluation_input_sha256"])
        files[name] = proof["prediction_sha256"]
        print(f"{key}: verified", flush=True)
    if len(input_traces) != 1:
        raise ValueError("Encoders did not receive identical ordered evaluation pixels")
    publish_json(sealed, {"study_id": plan["study_id"], "started_utc": starting["started_utc"],
                         "frozen_utc": now(), "locked_inputs": locked_inputs, "files": files,
                         "evaluation_input_sha256": input_traces.pop(), "images": len(ids)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-path", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--locked-inputs", type=json.loads, required=True)
    run(**vars(parser.parse_args()))
