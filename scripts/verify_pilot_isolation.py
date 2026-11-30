"""Rehearse training-side data scopes with generated arrays and Python open events."""

import argparse
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import random
from shutil import copyfile
import sys

import numpy as np
import torch

from weldstudy.augment import RadiographViews
from weldstudy.features import extract_features, fit_kmeans
from weldstudy.masked_data import MaskedArrayDataset
from weldstudy.models import paired_models
from weldstudy.pilot_scope import SIZES, scope_issues
from weldstudy.synthetic_run import write_fixture
from weldstudy.train import contrastive_batches, train_encoder


SEEDS = (17, 42, 101)
BATCH_SIZE = 4
STEPS = 3


class FixtureReadTrace:
    """Record and enforce opens under the generated input tree in this process."""

    def __init__(self, root):
        self.root = root.resolve()
        self.stage = None
        self.events = []
        sys.addaudithook(self._audit)

    @contextmanager
    def during(self, stage, allowed):
        self.stage = stage
        self.allowed = {p.resolve() for p in allowed}
        try:
            yield
        finally:
            self.stage = None

    def _audit(self, event, args):
        if event != "open" or self.stage is None or isinstance(args[0], int):
            return
        location = Path(os.fsdecode(args[0])).resolve()
        if not location.is_relative_to(self.root):
            return
        relative = location.relative_to(self.root).as_posix()
        allowed = location in self.allowed
        self.events.append({"stage": self.stage, "path": relative, "allowed": allowed})
        if not allowed:
            raise PermissionError(f"{self.stage}: {relative}")

    def opened_arrays(self, stage):
        return [
            Path(event["path"]).stem for event in self.events
            if event["stage"] == stage and event["allowed"] and event["path"].endswith(".npy")
        ]


def ident(number):
    return f"s_{number:032x}"


def fixture_scope():
    ids = [ident(i) for i in range(120)]
    components = {sample: f"fixture_component_{i // 2}" for i, sample in enumerate(ids)}
    partitions = {"training": ids[:72], "calibration": ids[72:84], "final": ids[84:]}
    pilot = ids[:12]
    fit = ids[:10]
    remaining = [ids[i:i+2] for i in range(12, 72, 2)]
    subsets = {}
    for seed in SEEDS:
        groups = remaining.copy()
        random.Random(seed).shuffle(groups)
        train_order = pilot + [sample for group in groups for sample in group]
        subsets[seed] = {size: train_order[:n] for size, n in zip(SIZES, (18, 36, 72))}
    return components, partitions, pilot, fit, subsets


def check_scope_examples(components, partitions, pilot, fit, subsets):
    if scope_issues(components, partitions, pilot, fit, subsets):
        raise AssertionError("Valid synthetic scope did not pass")

    # Different IDs from one source have been put in training and final evaluation.
    crossed = dict(components)
    final_id = partitions["final"][0]
    crossed[final_id] = crossed[pilot[0]]

    omitted = deepcopy(subsets)
    order = omitted[42]["S100"]
    order[:2], order[18:20] = order[18:20], order[:2]
    omitted[42] = {key: order[:len(value)] for key, value in omitted[42].items()}

    broken_order = deepcopy(subsets)
    broken_order[101]["S50"] = broken_order[101]["S100"][:16] + broken_order[101]["S100"][18:38]

    cases = {
        "cross_partition_source": (
            scope_issues(crossed, partitions, pilot, fit, subsets), "source_crosses_partitions", final_id,
        ),
        "pilot_member_omitted": (
            scope_issues(components, partitions, pilot, fit, omitted), "pilot_prefix_missing", pilot[0],
        ),
        "non_nested_size": (
            scope_issues(components, partitions, pilot, fit, broken_order),
            "non_nested_sizes", subsets[101]["S25"][-1],
        ),
        "calibration_id_in_fit_plan": (
            scope_issues(components, partitions, pilot, fit + [partitions["calibration"][0]], subsets),
            "fit_outside_pilot", partitions["calibration"][0],
        ),
    }
    for case, (problems, rule, member) in cases.items():
        if not any(row["rule"] == rule and member in row["sample_ids"] for row in problems):
            raise AssertionError(f"{case} did not locate {member}")
    return {name: problems for name, (problems, _, _) in cases.items()}


def dataset_paths(dataset, ids):
    return {dataset.root / "samples.csv", *(dataset.root / "arrays" / f"{sample}.npy" for sample in ids)}


def train_and_fit(model, name, trace, updates, calibration, pilot, fit, calibrate, device):
    transform = RadiographViews(size=(64, 96), brightness_jitter=0.12, flip_probability=0.5)
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.005, momentum=0.9)
    before = model.backbone.conv1.weight.detach().clone()
    with trace.during(f"{name}/update", dataset_paths(updates, pilot)):
        loaded = MaskedArrayDataset(updates.root)
        result = train_encoder(
            model, contrastive_batches(loaded, transform, batch_size=BATCH_SIZE, steps=STEPS,
                                       order_seed=101, augmentation_seed=102),
            optimizer, temperature=0.2, device=device,
        )
    exposures = {loaded.samples[i]["sample_id"]: v for i, v in result.exposures.items()}
    if (set(exposures) != set(pilot) or exposures != Counter(trace.opened_arrays(f"{name}/update"))
            or torch.equal(before, model.backbone.conv1.weight)):
        raise AssertionError(f"{name}: actual file opens and optimizer updates differ from pilot scope")

    buffers = {key: val.clone() for key, val in model.named_buffers()}
    position = {row["sample_id"]: i for i, row in enumerate(loaded.samples)}
    with trace.during(f"{name}/fit", dataset_paths(updates, fit)):
        vectors = extract_features(model, loaded, transform, [position[sample] for sample in fit],
                                   batch_size=BATCH_SIZE, device=device)
        centers = fit_kmeans(vectors)
    if trace.opened_arrays(f"{name}/fit") != fit or len(centers.labels_) != len(fit):
        raise AssertionError(f"{name}: actual features differ from the fit scope")
    with trace.during(f"{name}/calibration", dataset_paths(calibration, calibrate)):
        calibration = MaskedArrayDataset(calibration.root)
        vectors = extract_features(model, calibration, transform, range(len(calibration)),
                                   batch_size=BATCH_SIZE, device=device)
    if trace.opened_arrays(f"{name}/calibration") != calibrate or len(vectors) != len(calibrate):
        raise AssertionError(f"{name}: actual calibration inputs differ from the allowed list")
    torch.testing.assert_close(dict(model.named_buffers()), buffers, rtol=0, atol=0)
    return {
        "updates": len(result.losses), "unique_updates": len(exposures),
        "fit_rows": len(centers.labels_), "centers": centers.n_clusters,
        "calibration_rows": len(vectors), "frozen_bn_after_updates": True,
    }


def reject_opens(trace, updates, calibration, final, reference, pilot, fit):
    final_image = final.root / final.samples[0]["array_file"]
    calibration_image = calibration.root / calibration.samples[0]["array_file"]
    extra_fit_image = updates.root / updates.samples[-1]["array_file"]
    cases = {
        "read_final_manifest": (dataset_paths(updates, pilot), final.root / "samples.csv",
                                lambda: MaskedArrayDataset(final.root)),
        "read_final_array": (dataset_paths(updates, pilot), final_image, lambda: np.load(final_image)),
        "read_reference": (dataset_paths(updates, pilot), reference, reference.read_text),
        "calibration_array_in_update": (
            dataset_paths(updates, pilot), calibration_image, lambda: calibration[0],
        ),
        "calibration_array_in_fit": (
            dataset_paths(updates, fit), calibration_image, lambda: calibration[0],
        ),
        "extra_pilot_array_in_fit": (
            dataset_paths(updates, fit), extra_fit_image, lambda: updates[len(updates) - 1],
        ),
    }
    for case, (allowed, target, action) in cases.items():
        stage = f"denied/{case}"
        with trace.during(stage, allowed):
            try:
                action()
            except PermissionError:
                pass
            else:
                raise AssertionError(f"{case} opened a forbidden file")
        expected_path = target.relative_to(trace.root).as_posix()
        if trace.events[-1] != {"stage": stage, "path": expected_path, "allowed": False}:
            raise AssertionError(f"{case} did not record the expected denied path")
    return list(cases)


def check_manifest_row(out, updates):
    bad = out / "malformed_manifest"
    bad.mkdir()
    path = bad / "samples.csv"
    manifest = (updates.root / "samples.csv").read_text(encoding="utf-8")
    header, first, *_ = manifest.splitlines()
    path.write_text(f"{header}\n{first},synthetic-reference-cell\n", encoding="utf-8")
    relative = updates.samples[0]["array_file"]
    (bad / "arrays").mkdir()
    copyfile(updates.root / relative, bad / relative)
    try:
        MaskedArrayDataset(bad)
    except ValueError as exc:
        if "exactly two fields" in str(exc):
            return True
        raise
    raise AssertionError("A headerless extra manifest value reached the data loader")


def run(out, device):
    out.mkdir(parents=True)
    inputs = (out / "inputs").resolve()
    components, partitions, pilot, fit, subsets = fixture_scope()
    static_cases = check_scope_examples(components, partitions, pilot, fit, subsets)
    updates = write_fixture(inputs / "worker" / "pilot", len(pilot), 123)
    calibration = write_fixture(inputs / "worker" / "calibration", 12, 124, first_id=72)
    final = write_fixture(inputs / "custodian" / "final", 36, 125, first_id=84)
    reference = inputs / "custodian" / "references.csv"
    reference.write_text("sample_id,reference\n" + ident(84) + ",fixture_reference\n", encoding="utf-8")
    trace = FixtureReadTrace(inputs)
    baseline, spatial = paired_models(attention_at="layer3", hidden_dim=128, projection_dim=64,
                                    initialization_seed=17)
    models = {
        name: train_and_fit(model, name, trace, updates, calibration, pilot, fit, partitions["calibration"], device)
        for name, model in (("baseline", baseline), ("spatial", spatial))
    }
    if trace.opened_arrays("baseline/update") != trace.opened_arrays("spatial/update"):
        raise AssertionError("Paired encoders read different pilot orders")
    rejected = reject_opens(trace, updates, calibration, final, reference, pilot, fit)
    report = {
        "fixture": "generated_uint16", "device": str(device),
        "partition_counts": {role: len(ids) for role, ids in partitions.items()},
        "partition_components": {role: len({components[sample] for sample in ids})
                                 for role, ids in partitions.items()},
        "training_size_counts": {seed: {size: len(ids) for size, ids in split.items()}
                                 for seed, split in subsets.items()},
        "pilot_ids": pilot, "fit_ids": fit, "calibration_ids": partitions["calibration"],
        "scope_rejections": static_cases, "read_rejections": rejected,
        "headerless_csv_value_rejected": check_manifest_row(out, updates), "models": models,
    }
    scope = {"components": components, "partitions": partitions, "pilot": pilot,
             "center_fit": fit, "sizes_by_seed": subsets}
    (out / "scope.json").write_text(json.dumps(scope, indent=2) + "\n", encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (out / "open_events.jsonl").open("w", encoding="utf-8") as file:
        for event in trace.events:
            file.write(json.dumps(event) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    arguments = parser.parse_args()
    torch.set_num_threads(2)
    run(arguments.out, torch.device(arguments.device))
