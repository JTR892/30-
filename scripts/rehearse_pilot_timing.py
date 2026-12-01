"""Exercise the pilot timing procedure on generated data."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np
import torch

from weldstudy.augment import RadiographViews
from weldstudy.features import extract_features, fit_kmeans
from weldstudy.models import paired_models
from weldstudy.synthetic_run import write_fixture
from weldstudy.train import ContrastiveSchedule, train_encoder


def measure(device, operation):
    if device.type == "mps":
        torch.mps.synchronize()
    start = perf_counter()
    value = operation()
    if device.type == "mps":
        torch.mps.synchronize()
    return value, perf_counter() - start


def iteration_digest(batch):
    h = hashlib.sha256(json.dumps(batch.indices).encode())
    for view in (batch.view_one, batch.view_two):
        h.update(view.numpy().tobytes())
    return h.hexdigest()


def profile(dataset, transform, model, device, settings, feature_path):
    model.to(device)
    schedule = ContrastiveSchedule(
        dataset, transform, batch_size=settings["batch_size"],
        order_seed=settings["order_seed"], augmentation_seed=settings["augmentation_seed"],
    )
    optimizer = torch.optim.SGD(
        model.parameters(), lr=settings["learning_rate"], momentum=settings["momentum"],
    )
    before = model.backbone.conv1.weight.detach().clone()
    before_gate = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if name.startswith("after_")
    }
    warmup = settings["warmup_steps"]
    total_steps = warmup + settings["measured_steps"]
    batches = schedule.batches(total_steps)
    measurements, batch_digests = [], []
    exposures = Counter()
    for step in range(1, total_steps + 1):
        batch, prep = measure(device, lambda: next(batches))
        trace, update = measure(device, lambda: train_encoder(
            model, (batch,), optimizer, temperature=settings["temperature"], device=device))
        batch_digests.append(iteration_digest(batch))
        exposures.update(trace.exposures)
        if step > warmup:
            row = {
                "step": step,
                "prepare_seconds": prep,
                "update_seconds": update,
                "original_images": sum(trace.exposures.values()),
                "views": batch.view_one.shape[0] + batch.view_two.shape[0],
                "loss": trace.losses[0],
            }
            if device.type == "mps":
                row["mps_after_update_allocated_bytes"] = torch.mps.current_allocated_memory()
                row["mps_after_update_driver_bytes"] = torch.mps.driver_allocated_memory()
            measurements.append(row)

    if set(exposures) != set(range(len(dataset))) or torch.equal(model.backbone.conv1.weight, before):
        raise RuntimeError("Generated images did not cover the fixture or update the shared backbone")
    named = dict(model.named_parameters())
    if not all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in named.values()):
        raise RuntimeError("A gradient is missing or nonfinite")
    if any(torch.equal(named[name], value) or float(named[name].grad.norm()) <= 0
           for name, value in before_gate.items()):
        raise RuntimeError("The spatial gate did not have a finite nonzero update")
    features, feature_seconds = measure(device, lambda: extract_features(
        model, dataset, transform, range(len(dataset)), batch_size=settings["batch_size"], device=device))
    fit, fit_seconds = measure(device, lambda: fit_kmeans(features))
    _, write_seconds = measure(device, lambda: np.save(feature_path, features, allow_pickle=False))
    assert fit.cluster_centers_.shape == (9, 512)

    return {
        "ordered_batch_digests": batch_digests,
        "total_updates": len(batch_digests),
        "total_original_image_exposures": sum(exposures.values()),
        "unique_images": len(exposures),
        "steps": measurements,
        "feature_shape": list(features.shape),
        "feature_seconds": feature_seconds,
        "fit_seconds": fit_seconds,
        "feature_write_seconds": write_seconds,
    }


def summarize(results):
    rows = [step for repetition in results for step in repetition["steps"]]
    times = [x["update_seconds"] for x in rows]
    prepare = [x["prepare_seconds"] for x in rows]
    images = sum(x["original_images"] for x in rows)
    assert all(x["views"] == 2 * x["original_images"] for x in rows)
    return {
        "steps_measured": len(rows),
        "original_images_measured": images,
        "views_measured": sum(x["views"] for x in rows),
        "update_seconds_min_median_max": [min(times), median(times), max(times)],
        "prepare_seconds_min_median_max": [min(prepare), median(prepare), max(prepare)],
        "original_images_per_second_prepare_plus_update": images / (sum(times) + sum(prepare)),
        "feature_seconds": [x["feature_seconds"] for x in results],
        "fit_seconds": [x["fit_seconds"] for x in results],
        "feature_write_seconds": [x["feature_write_seconds"] for x in results],
    }


def run(out, device):
    out.mkdir(parents=True)
    settings = {
        "image_count": 16, "batch_size": 4, "warmup_steps": 2, "measured_steps": 5,
        "repetitions": 2, "initialization_seed": 17, "order_seed": 101, "augmentation_seed": 102,
        "fixture_seed": 20261201, "learning_rate": 0.005, "momentum": 0.9,
        "temperature": 0.2, "image_size": [64, 96],
    }
    dataset = write_fixture(out / "fixture", settings["image_count"], settings["fixture_seed"])
    transform = RadiographViews(tuple(settings["image_size"]), brightness_jitter=0.12, flip_probability=0.5)
    runs = {name: [] for name in ("baseline", "layer3", "layer4")}
    for repetition in range(settings["repetitions"]):
        config = dict(hidden_dim=128, projection_dim=64, initialization_seed=settings["initialization_seed"])
        baseline, layer3 = paired_models(attention_at="layer3", **config)
        other_baseline, layer4 = paired_models(attention_at="layer4", **config)
        shared = baseline.state_dict()
        for model in (layer3, other_baseline, layer4):
            candidate = model.state_dict()
            if any(not torch.equal(value, candidate[key]) for key, value in shared.items()):
                raise RuntimeError("Paired shared parameters differ before updates")
        del other_baseline
        models = [("baseline", baseline), ("layer3", layer3), ("layer4", layer4)]
        if repetition % 2:
            models.reverse()
        for name, model in models:
            feature_path = out / f"{name}-repeat-{repetition + 1}.npy"
            runs[name].append(profile(dataset, transform, model, device, settings, feature_path))
            model.to("cpu")
        digests = [runs[name][-1]["ordered_batch_digests"] for name in runs]
        if any(seq != digests[0] for seq in digests[1:]):
            raise RuntimeError("Paired preparations consumed different arrays or augmentations")
    report = {
        "fixture": "generated_uint16",
        "device": str(device),
        "settings": settings,
        "versions": {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__},
        "memory_measurement": "MPS allocator snapshots after completed updates" if device.type == "mps" else None,
        "paired_batches_match": True,
        "runs": runs,
        "summary": {name: summarize(results) for name, results in runs.items()},
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.out, torch.device(args.device))
