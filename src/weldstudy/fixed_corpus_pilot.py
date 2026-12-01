"""Train and freeze a matched pair on an isolated, image-only cohort."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import sklearn
import torch
import torchvision

from .augment import RadiographViews
from .features import extract_features, fit_kmeans
from .masked_data import MaskedArrayDataset
from .models import paired_models
from .review_tasks import write_json
from .train import ContrastiveSchedule, train_encoder
from .xml_audit import sha256_file


def sealed_dataset(plan_path, view, seal_path):
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if (seal["study_id"] != plan["study_id"] or seal["plan_sha256"] != sha256_file(plan_path)
            or seal["manifest_sha256"] != sha256_file(view / "samples.csv")):
        raise ValueError("Training inputs differ from the frozen cohort and protocol")
    dataset = MaskedArrayDataset(view)
    observed = {row["sample_id"]: sha256_file(view / row["array_file"]) for row in dataset.samples}
    if len(dataset) != plan["cohort_size"] or observed != seal["array_sha256"]:
        raise ValueError("Mask directory differs from the sealed sample set")
    return plan, dataset


def train_pair(plan, dataset, out):
    device = torch.device(plan["device"])
    torch.set_num_threads(2)
    transform = RadiographViews(
        size=tuple(plan["image_size"]), brightness_jitter=plan["brightness_jitter"],
        flip_probability=plan["flip_probability"],
    )
    baseline, attention = paired_models(attention_at=plan["attention_at"], hidden_dim=plan["hidden_dim"],
                                        projection_dim=plan["projection_dim"],
                                        initialization_seed=plan["initialization_seed"])
    shared = baseline.state_dict()
    attention_state = attention.state_dict()
    if any(not torch.equal(value, attention_state[key]) for key, value in shared.items()):
        raise RuntimeError("Shared initial parameters and buffers differ")
    original = {key: shared[key].clone() for key in ("backbone.conv1.weight", "projector.0.weight")}
    gate_name = f"after_{plan['attention_at']}.conv.weight"
    original_gate = attention_state[gate_name].clone()
    del shared, attention_state

    sample_ids = np.array([row["sample_id"] for row in dataset.samples])
    matching_views = None
    reports = {}
    for name, model in (("baseline", baseline), ("spatial", attention)):
        model.to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=plan["learning_rate"], momentum=plan["momentum"])
        schedule = ContrastiveSchedule(dataset, transform, batch_size=plan["batch_size"],
                                       order_seed=plan["order_seed"], augmentation_seed=plan["augmentation_seed"])
        step_keys = []

        def batches():
            for batch in schedule.batches(plan["updates"]):
                trace_hash = hashlib.sha256(np.asarray(batch.indices, dtype="<i8").tobytes())
                trace_hash.update(batch.view_one.numpy().tobytes())
                trace_hash.update(batch.view_two.numpy().tobytes())
                step_keys.append(trace_hash.hexdigest())
                yield batch

        print(f"{name}: starting {plan['updates']} optimizer updates", flush=True)
        start = perf_counter()
        trace = train_encoder(model, batches(), optimizer, temperature=plan["temperature"], device=device)
        if device.type == "mps":
            torch.mps.synchronize()
        train_seconds = perf_counter() - start
        if matching_views is None:
            matching_views = step_keys
        elif step_keys != matching_views:
            raise RuntimeError("Paired runs saw different batches or augmentations")
        if (len(trace.losses) != plan["updates"] or set(trace.exposures) != set(range(len(dataset)))
                or sum(trace.exposures.values()) != plan["updates"] * plan["batch_size"]):
            raise RuntimeError("Completed updates do not cover the sealed cohort at the declared budget")

        params = dict(model.named_parameters())
        if not all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in params.values()):
            raise FloatingPointError("Last-step gradients must be finite")
        if any(torch.equal(params[key].detach().cpu(), value) for key, value in original.items()):
            raise RuntimeError("Shared backbone or projection parameters did not move")
        gate_norm = None
        if name == "spatial":
            gate_norm = float(params[gate_name].grad.norm())
            if gate_norm <= 0 or torch.equal(params[gate_name].detach().cpu(), original_gate):
                raise RuntimeError("The spatial branch did not receive or apply a gradient")
        checkpoint = out / f"{name}.pt"
        torch.save({"model": model.state_dict(), "final_step": len(trace.losses), "plan": plan}, checkpoint)

        start = perf_counter()
        features = extract_features(model, dataset, transform, range(len(dataset)),
                                    batch_size=plan["batch_size"], device=device)
        feature_seconds = perf_counter() - start
        start = perf_counter()
        fitted = fit_kmeans(features, k=plan["k"], seed=plan["kmeans_seed"])
        assignments = fitted.predict(features)
        fit_seconds = perf_counter() - start
        np.savez(out / f"{name}_clusters.npz", sample_ids=sample_ids, features=features,
                 assignments=assignments, centers=fitted.cluster_centers_)
        reports[name] = {
            "updates": len(trace.losses), "unique_images_in_updates": len(trace.exposures),
            "image_exposures": sum(trace.exposures.values()),
            "per_image_exposures": [trace.exposures[i] for i in range(len(dataset))],
            "training_seconds_with_batch_preparation": train_seconds,
            "feature_seconds": feature_seconds, "center_fit_and_assignment_seconds": fit_seconds,
            "losses": trace.losses, "cluster_sizes": np.bincount(assignments, minlength=plan["k"]).tolist(),
            "spatial_last_gradient_norm": gate_norm, "finite_gradients_last_step": True,
        }
        model.to("cpu")
        print(f"{name}: updated and assigned {len(dataset)} images", flush=True)
    return reports, matching_views


def run(plan_path, view, seal_path, out):
    started = datetime.now(timezone.utc).isoformat()
    plan, dataset = sealed_dataset(plan_path, view, seal_path)
    if out.resolve().is_relative_to(view.resolve()):
        raise ValueError("Keep results outside the sealed model inputs")
    out.mkdir(parents=True)
    reports, step_keys = train_pair(plan, dataset, out)
    write_json(out / "training_summary.json", {
        "study_id": plan["study_id"], "started_utc": started, "device": plan["device"],
        "python": platform.python_version(), "torch": str(torch.__version__), "torchvision": torchvision.__version__,
        "sklearn": sklearn.__version__, "numpy": np.__version__,
        "shared_initial_state_verified": True, "same_batch_digests": step_keys, "runs": reports,
    })
    names = ("baseline.pt", "spatial.pt", "baseline_clusters.npz", "spatial_clusters.npz", "training_summary.json")
    write_json(out / "outputs_frozen.json", {
        "study_id": plan["study_id"], "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "plan_sha256": sha256_file(plan_path), "input_seal_sha256": sha256_file(seal_path),
        "files": {name: sha256_file(out / name) for name in names},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("plan-path", "view", "seal-path", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    run(**vars(parser.parse_args()))
