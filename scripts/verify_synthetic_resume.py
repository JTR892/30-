"""Compare continuous training to checkpoint recovery in a new Python process."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch

from weldstudy.augment import RadiographViews
from weldstudy.models import paired_models
from weldstudy.synthetic_run import write_fixture
from weldstudy.train import ContrastiveSchedule, train_encoder


STEPS = 5
STOP = 2
IMAGE_COUNT = 11
BATCH_SIZE = 4
ATOL = 1e-6
MODELS = ("baseline", "layer3", "layer4")


def observed_batches(batches, log):
    for batch in batches:
        checksums = [hashlib.sha256(view.numpy().tobytes()).hexdigest()
                     for view in (batch.view_one, batch.view_two)]
        log.append({"indices": list(batch.indices), "view_checksums": checksums})
        yield batch


def run_phase(out, phase, device):
    torch.set_num_threads(4)
    torch.manual_seed(("continuous", "prefix", "resumed").index(phase) + 19)
    directory = out / phase
    dataset = write_fixture(directory / "training_fixture", IMAGE_COUNT, 20261130)
    transform = RadiographViews(size=(64, 96), brightness_jitter=0.12, flip_probability=0.5)
    settings = {"hidden_dim": 128, "projection_dim": 64, "initialization_seed": 17}
    baseline, layer3 = paired_models(attention_at="layer3", **settings)
    _, layer4 = paired_models(attention_at="layer4", **settings)
    for name, model in zip(MODELS, (baseline, layer3, layer4)):
        model.to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.005, momentum=0.9)
        schedule = ContrastiveSchedule(dataset, transform, batch_size=BATCH_SIZE, order_seed=101, augmentation_seed=102)
        log, losses, exposures = [], [], Counter()
        end = STOP if phase == "prefix" else STEPS
        if phase == "resumed":
            checkpoint = torch.load(out / "prefix" / f"{name}.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            schedule.load_state_dict(checkpoint["schedule"])
            torch.set_rng_state(checkpoint["torch_cpu_rng"])
            if device.type == "mps":
                torch.mps.set_rng_state(checkpoint["torch_mps_rng"])
            log, losses, exposures = checkpoint["batches"], checkpoint["losses"], Counter(checkpoint["exposures"])
            if len(losses) != STOP or schedule.next_step != STOP:
                raise RuntimeError("Resume point must match the saved optimizer updates")
        batches = observed_batches(schedule.batches(end - schedule.next_step), log)
        trace = train_encoder(model, batches, optimizer, temperature=0.2, device=device)
        exposures.update(trace.exposures)
        losses.extend(trace.losses)
        if device.type == "mps":
            torch.mps.synchronize()
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "schedule": schedule.state_dict(), "torch_cpu_rng": torch.get_rng_state(),
                    "torch_mps_rng": torch.mps.get_rng_state() if device.type == "mps" else None,
                    "batches": log, "losses": losses, "exposures": dict(exposures)}, directory / f"{name}.pt")


def compare(out, device):
    runs = {}
    for name in MODELS:
        full = torch.load(out / "continuous" / f"{name}.pt", map_location="cpu", weights_only=True)
        prefix = torch.load(out / "prefix" / f"{name}.pt", map_location="cpu", weights_only=True)
        resumed = torch.load(out / "resumed" / f"{name}.pt", map_location="cpu", weights_only=True)
        if full["batches"] != resumed["batches"] or full["batches"][:STOP] != prefix["batches"]:
            raise AssertionError(f"{name} batch indices or augmented views differ")
        exposures = Counter(index for batch in full["batches"] for index in batch["indices"])
        if set(exposures) != set(range(IMAGE_COUNT)) or exposures != full["exposures"] or exposures != resumed["exposures"]:
            raise AssertionError(f"{name} actual update coverage differs")
        if full["schedule"]["next_step"] != STEPS or resumed["schedule"]["next_step"] != STEPS:
            raise AssertionError(f"{name} update count differs")
        torch.testing.assert_close(full["schedule"], resumed["schedule"], rtol=0, atol=0)
        # CPU and MPS global generators are compared to the prefix's saved state.
        # The explicit augmentation generator is the one consumed during updates.
        for key in ("torch_cpu_rng", "torch_mps_rng"):
            torch.testing.assert_close(prefix[key], resumed[key], rtol=0, atol=0)
        for key in ("model", "optimizer", "losses"):
            torch.testing.assert_close(full[key], resumed[key], rtol=0, atol=ATOL)
        model_diff = max((tensor - resumed["model"][key]).abs().max().item()
                         for key, tensor in full["model"].items())
        momenta = full["optimizer"]["state"]
        optimizer_diff = max((state["momentum_buffer"] - resumed["optimizer"]["state"][key]["momentum_buffer"])
                             .abs().max().item() for key, state in momenta.items())
        runs[name] = {"updates": len(resumed["losses"]), "unique_images": len(exposures),
                      "exposures": sum(exposures.values()), "view_and_index_match": True,
                      "model_max_abs_difference": model_diff, "optimizer_max_abs_difference": optimizer_diff,
                      "loss_max_abs_difference": max(abs(a - b) for a, b in zip(full["losses"], resumed["losses"]))}
    result = {"device": device, "image_count": IMAGE_COUNT, "batch_size": BATCH_SIZE,
              "saved_step": STOP, "final_step": STEPS, "absolute_tolerance": ATOL, "runs": runs}
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", choices=("continuous", "prefix", "resumed"))
    args = parser.parse_args()
    if args.phase:
        run_phase(args.out, args.phase, torch.device(args.device))
        return
    args.out.mkdir(parents=True)
    for phase in ("continuous", "prefix", "resumed"):
        print(f"Running {phase} on {args.device}", flush=True)
        subprocess.run([sys.executable, __file__, "--device", args.device, "--out", str(args.out), "--phase", phase], check=True)
    print(json.dumps(compare(args.out, args.device), indent=2))


if __name__ == "__main__":
    main()
