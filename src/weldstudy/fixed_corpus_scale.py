"""Run sealed, paired training sizes on one fixed exploratory image cohort."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from tempfile import mkdtemp

import numpy as np
import sklearn
import torch
import torchvision

from .features import fit_kmeans
from .fixed_corpus_pilot import sealed_dataset, train_pair
from .review_tasks import write_json
from .xml_audit import sha256_file


MODELS = ("baseline", "spatial")
PAIR_FILES = ("baseline.pt", "spatial.pt", "baseline_clusters.npz", "spatial_clusters.npz",
              "baseline_common.npz", "spatial_common.npz", "pair_summary.json")


class CountedPrefix:
    """Expose one registered training prefix and record actual array reads."""

    def __init__(self, dataset, size):
        self.dataset = dataset
        self.samples = dataset.samples[:size]
        self.reads = Counter()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError("Image index outside the registered training prefix")
        array = self.dataset[index]
        self.reads[index] += 1
        return array


def cases(plan):
    sizes = plan["sizes"]
    seeds = [item["initialization_seed"] for item in plan["repeats"]]
    exposures = plan["updates"] * plan["batch_size"]
    if (not sizes or sizes != sorted(set(sizes)) or sizes[0] != plan["common_count"] or sizes[-1] != plan["cohort_size"]
            or plan["common_count"] < max(plan["k"], plan["batch_size"]) or len(seeds) != len(set(seeds))
            or not seeds or any(exposures < size or exposures % size for size in sizes)):
        raise ValueError("Use nested prefixes with complete coverage and distinct repeat seeds")
    for repeat in plan["repeats"]:
        for size in sizes:
            name = f"seed{repeat['initialization_seed']}-n{size}"
            yield name, {**plan, **repeat, "run_id": name, "cohort_size": size}


def save_common_fits(directory, plan):
    count = plan["common_count"]
    for model in MODELS:
        with np.load(directory / f"{model}_clusters.npz", allow_pickle=False) as output:
            ids = output["sample_ids"][:count]
            features = output["features"][:count]
            if count == plan["cohort_size"]:
                centers = output["centers"]
                assignments = output["assignments"]
            else:
                centers_fit = fit_kmeans(features, k=plan["k"], seed=plan["kmeans_seed"])
                centers = centers_fit.cluster_centers_
                assignments = centers_fit.predict(features)
        np.savez(directory / f"{model}_common.npz", sample_ids=ids, centers=centers, assignments=assignments)


def run_pair(directory, plan, dataset, input_hash):
    if directory.exists():
        proof = json.loads((directory / "pair_frozen.json").read_text(encoding="utf-8"))
        if (proof["locked_inputs"] != input_hash or proof["recipe"] != plan
                or set(proof["files"]) != set(PAIR_FILES)
                or any(sha256_file(directory / name) != value for name, value in proof["files"].items())):
            raise ValueError(f"Saved pair differs from its frozen record: {directory.name}")
        print(f"{directory.name}: verified saved pair", flush=True)
        return proof

    print(f"{directory.name}: beginning matched pair", flush=True)
    attempt = Path(mkdtemp(prefix=f".{directory.name}-", dir=directory.parent))
    prefix = CountedPrefix(dataset, plan["cohort_size"])
    reports, batch_digests = train_pair(plan, prefix, attempt)
    per_image = plan["updates"] * plan["batch_size"] // len(prefix)
    observed = [prefix.reads[i] for i in range(len(prefix))]
    if observed != [2 * (per_image + 1)] * len(prefix):
        raise RuntimeError("Array reads differ from two training passes and feature extraction at the registered budget")
    save_common_fits(attempt, plan)
    write_json(attempt / "pair_summary.json", {
        "run_id": plan["run_id"], "same_batch_digests": batch_digests, "array_reads_by_row": observed,
        "runs": reports,
    })
    proof = {
        "recipe": plan, "locked_inputs": input_hash, "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "files": {name: sha256_file(attempt / name) for name in PAIR_FILES},
    }
    write_json(attempt / "pair_frozen.json", proof)
    attempt.rename(directory)
    print(f"{directory.name}: frozen both fits", flush=True)
    return proof


def run(plan_path, view, seal_path, out):
    started = datetime.now(timezone.utc).isoformat()
    plan, dataset = sealed_dataset(plan_path, view, seal_path)
    recipes = list(cases(plan))
    if out.resolve().is_relative_to(view.resolve()) or (out / "outputs_frozen.json").exists():
        raise ValueError("Use a separate output directory without a completed matrix")
    out.mkdir(parents=True, exist_ok=True)
    locks = {"plan_sha256": sha256_file(plan_path), "input_seal_sha256": sha256_file(seal_path),
             "matrix_runner_sha256": sha256_file(Path(__file__)),
             "pair_runner_sha256": sha256_file(Path(__file__).with_name("fixed_corpus_pilot.py"))}
    start_path = out / "matrix_start.json"
    if start_path.exists():
        original = json.loads(start_path.read_text(encoding="utf-8"))
        if original["locked_inputs"] != locks:
            raise ValueError("Keep the original code and input versions when completing a partial matrix")
        started = original["started_utc"]
    else:
        write_json(start_path, {"started_utc": started, "locked_inputs": locks})
    files = {"matrix_start.json": sha256_file(start_path)}
    for name, recipe in recipes:
        proof = run_pair(out / name, recipe, dataset, locks)
        files.update({f"{name}/{file}": sha for file, sha in proof["files"].items()})
        files[f"{name}/pair_frozen.json"] = sha256_file(out / name / "pair_frozen.json")
    write_json(out / "outputs_frozen.json", {
        "study_id": plan["study_id"], "started_utc": started, "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "locked_inputs": locks, "paired_runs": [name for name, _ in recipes], "device": plan["device"],
        "python": platform.python_version(), "torch": str(torch.__version__), "torchvision": torchvision.__version__,
        "sklearn": sklearn.__version__, "numpy": np.__version__, "files": files,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("plan-path", "view", "seal-path", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    run(**vars(parser.parse_args()))
