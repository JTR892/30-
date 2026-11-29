"""Exercise the full encoder path on generated uint16 arrays."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import platform
import time

import numpy as np
import sklearn
import torch
import torchvision

from .augment import RadiographViews
from .features import extract_features, fit_scoped_centers
from .masked_data import FIELDS, MaskedArrayDataset
from .models import paired_models
from .train import contrastive_batches, train_encoder


def write_fixture(root: Path, count: int, seed: int, first_id: int = 0) -> MaskedArrayDataset:
    arrays = root / "arrays"
    arrays.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    with (root / "samples.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for index in range(first_id, first_id + count):
            height, width = 37 + index * 11 % 58, 45 + index * 19 % 98
            y, x = np.ogrid[:height, :width]
            pattern = ((x * (index + 5) + y * (index + 11)) % 83 < 20) * 26000
            noise = rng.integers(0, 8192, size=(height, width), dtype=np.uint16)
            pixels = (pattern + noise + index * 379).astype(np.uint16)
            ident = f"s_{index:032x}"
            relative = f"arrays/{ident}.npy"
            np.save(root / relative, pixels, allow_pickle=False)
            writer.writerow({"sample_id": ident, "array_file": relative})
    return MaskedArrayDataset(root)


def run(out: Path, device: torch.device) -> dict:
    out.mkdir(parents=True)
    settings = {
        "fixture_seed": 20261130,
        "initialization_seed": 17,
        "order_seed": 101,
        "augmentation_seed": 102,
        "train_count": 40,
        "common_count": 10,
        "evaluation_count": 12,
        "batch_size": 4,
        "steps": 11,
        "temperature": 0.2,
        "learning_rate": 0.005,
        "momentum": 0.9,
        "hidden_dim": 128,
        "projection_dim": 64,
    }
    transform = RadiographViews(size=(64, 96), brightness_jitter=0.12, flip_probability=0.5)
    train_count = settings["train_count"]
    eval_count = settings["evaluation_count"]
    training = write_fixture(out / "training_fixture", train_count, settings["fixture_seed"])
    evaluation = write_fixture(
        out / "evaluation_fixture", eval_count, settings["fixture_seed"] + 1, first_id=train_count,
    )
    train_ids = {row["sample_id"] for row in training.samples}
    eval_ids = {row["sample_id"] for row in evaluation.samples}
    if train_ids & eval_ids:
        raise RuntimeError("Evaluation fixture IDs overlap the training fixture")
    batch_size = settings["batch_size"]
    batches = tuple(contrastive_batches(
        training, transform,
        batch_size=batch_size, steps=settings["steps"],
        order_seed=settings["order_seed"], augmentation_seed=settings["augmentation_seed"],
    ))
    init = {key: settings[key] for key in ("hidden_dim", "projection_dim", "initialization_seed")}
    baseline, layer3 = paired_models(attention_at="layer3", **init)
    second_baseline, layer4 = paired_models(attention_at="layer4", **init)
    shared = {key: value.clone() for key, value in baseline.state_dict().items()}
    for model in (second_baseline, layer3, layer4):
        torch.testing.assert_close(
            {key: model.state_dict()[key] for key in shared}, shared, rtol=0, atol=0,
        )
    del second_baseline

    report = {
        "fixture": "generated_uint16",
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "torch_threads": torch.get_num_threads(),
        "settings": settings,
        "torchvision_weights": None,
        "transform": asdict(transform),
        "same_shared_initial_state": True,
        "training_evaluation_ids_disjoint": True,
        "shared_batch_indices": [batch.indices for batch in batches],
        "runs": {},
    }
    for name, model in (("baseline", baseline), ("layer3", layer3), ("layer4", layer4)):
        model.to(device)
        optimizer = torch.optim.SGD(
            model.parameters(), lr=settings["learning_rate"], momentum=settings["momentum"],
        )
        start = time.perf_counter()
        trace = train_encoder(model, batches, optimizer, temperature=settings["temperature"], device=device)
        if device.type == "mps":
            torch.mps.synchronize()
        elapsed = time.perf_counter() - start
        if set(trace.exposures) != set(range(train_count)):
            raise RuntimeError("A training fixture was missing from the optimizer updates")

        parameters = dict(model.named_parameters())
        shared_updated = [
            key for key in ("backbone.conv1.weight", "projector.0.weight")
            if not torch.equal(parameters[key].detach().cpu(), shared[key])
        ]
        if len(shared_updated) != 2 or not all(
            p.grad is not None and torch.isfinite(p.grad).all().item() for p in parameters.values()
        ):
            raise RuntimeError("Check the shared parameter updates and gradients")
        gate_weights = [p for key, p in parameters.items() if key.startswith("after_")]
        gate_gradient_norm = float(gate_weights[0].grad.norm()) if gate_weights else None
        if gate_weights and gate_gradient_norm <= 0:
            raise RuntimeError("The spatial gate needs a nonzero gradient")

        checkpoint_path = out / f"{name}.pt"
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "final_step": len(trace.losses),
            "settings": settings,
            "position": name,
        }, checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        torch.testing.assert_close(
            checkpoint["model"], {k: v.cpu() for k, v in model.state_dict().items()}, rtol=0, atol=0,
        )
        model.load_state_dict(checkpoint["model"])

        buffers = {key: value.clone() for key, value in model.named_buffers()}
        train_features = extract_features(
            model, training, transform, range(train_count), batch_size=batch_size, device=device,
        )
        fits = fit_scoped_centers(train_features, settings["common_count"])
        evaluation_features = extract_features(
            model, evaluation, transform, range(eval_count), batch_size=batch_size, device=device,
        )
        torch.testing.assert_close(dict(model.named_buffers()), buffers, rtol=0, atol=0)

        arrays = {
            "train_features": train_features,
            "evaluation_features": evaluation_features,
            "evaluation_ids": np.asarray([row["sample_id"] for row in evaluation.samples]),
        }
        for fit_name, fitted in fits.items():
            centers = fitted.cluster_centers_
            if len(np.unique(centers, axis=0)) != fitted.n_clusters:
                raise RuntimeError(f"{fit_name} did not produce distinct synthetic centers")
            assignments = fitted.predict(evaluation_features)
            distances = np.linalg.norm(
                evaluation_features.astype(np.float64)[:, None, :] - centers, axis=2,
            )
            np.testing.assert_array_equal(assignments, distances.argmin(axis=1))
            arrays[f"{fit_name}_centers"] = centers
            arrays[f"{fit_name}_assignments"] = assignments
        np.savez(out / f"{name}_features.npz", **arrays)
        report["runs"][name] = {
            "trainable_parameters": sum(p.numel() for p in parameters.values()),
            "gate_gradient_norm_last_step": gate_gradient_norm,
            "finite_gradients_last_step": True,
            "shared_weights_updated": shared_updated,
            "training_seconds_synthetic_batches_only": elapsed,
            "updates": len(trace.losses),
            "unique_images_in_updates": len(trace.exposures),
            "exposures": sum(trace.exposures.values()),
            "losses": trace.losses,
            "checkpoint_reload": True,
            "train_feature_shape": train_features.shape,
            "evaluation_feature_shape": evaluation_features.shape,
            "max_feature_norm_error": float(
                max(np.abs(np.linalg.norm(x, axis=1) - 1).max() for x in (train_features, evaluation_features))
            ),
            "evaluation_bn_buffers_unchanged": True,
            "center_shapes": {key: fit.cluster_centers_.shape for key, fit in fits.items()},
            "nearest_center_independent_match": True,
            "assigned_counts": {key: len(arrays[f"{key}_assignments"]) for key in fits},
        }
        model.cpu()

    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    report = run(args.out, torch.device(args.device))
    for name, item in report["runs"].items():
        print(f"{name}: {item['updates']} updates, {item['unique_images_in_updates']} unique images, "
              f"evaluation features {tuple(item['evaluation_feature_shape'])}")


if __name__ == "__main__":
    main()
