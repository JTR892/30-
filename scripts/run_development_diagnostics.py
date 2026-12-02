"""Compare defect co-clustering and score composition on frozen development assignments."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from weldstudy import development_composition, development_pairs
from weldstudy.xml_audit import sha256_file


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_development(plan, short_work, long_work, private):
    parent_path = private / "budget_comparison.json"
    registered = private / "registration.json"
    original = read(parent_path)
    if sha256_file(registered) != original["registration_sha256"]:
        raise ValueError("Development results differ from the registered budget comparison")
    inputs = {"parent_result": sha256_file(parent_path), "parent_registration": sha256_file(registered)}
    panel_ids = None
    assignments = {}
    for u, work, matrix_hash in zip(plan["updates"], (short_work, long_work), original["matrix_sha256"], strict=True):
        matrix_path = work / "run/outputs_frozen.json"
        matrix = read(matrix_path)
        seal = work / "input_seal.json"
        manifest = work / "view/samples.csv"
        if (sha256_file(matrix_path) != matrix_hash or matrix["study_id"] != plan["parents"][str(u)]
                or sha256_file(seal) != matrix["locked_inputs"]["input_seal_sha256"]
                or sha256_file(manifest) != read(seal)["manifest_sha256"]):
            raise ValueError("Development allocation or parent prediction freeze changed")
        inputs[f"matrix_u{u}"] = matrix_hash
        with manifest.open(encoding="utf-8", newline="") as stream:
            ids = [r["sample_id"] for r in csv.DictReader(stream)]
        n = plan["common_count"]
        if len(set(ids)) != len(ids) or len(ids) < max(plan["sizes"]) or (panel_ids is not None and ids[:n] != panel_ids):
            raise ValueError("Budgets require the same ordered common development panel")
        panel_ids = ids[:n]
        for size, seed, arm, fit in product(plan["sizes"], plan["seeds"], plan["models"], plan["fits"]):
            suffix = {"common": "common", "own": "clusters"}[fit]
            name = f"seed{seed}-n{size}/{arm}_{suffix}.npz"
            source = work / "run" / name
            if sha256_file(source) != matrix["files"][name]:
                raise ValueError("A development assignment archive differs from its freeze")
            count = n if fit == "common" else size
            with np.load(source, allow_pickle=False) as data:
                values = data["assignments"]
                if (data["sample_ids"].tolist() != ids[:count] or values.shape != (count,)
                        or values.dtype.kind not in "iu" or not np.all((values >= 0) & (values < 9))):
                    raise ValueError("Invalid or misaligned K=9 assignments")
                assignments[u, size, seed, arm, fit] = values[:n].copy()

    refs = private / "prepared/references.private.jsonl"
    inputs["development_references"] = sha256_file(refs)
    if inputs["development_references"] != read(registered)["original_reference_sha256"]:
        raise ValueError("The development reference version changed")
    keep = set(panel_ids)
    with refs.open(encoding="utf-8") as stream:
        rows = [row for row in map(json.loads, stream) if row["sample_id"] in keep]
    by_id = {r["sample_id"]: r["reference_label"] for r in rows}
    if by_id.keys() != keep or len(rows) != len(keep):
        raise ValueError("The common panel requires one development reference per image")
    labels = [by_id[s] for s in panel_ids]
    if Counter(labels) != original["common_reference_counts"]:
        raise ValueError("Reference counts differ from the earlier report")
    return panel_ids, labels, assignments, original, inputs


def run(plan_path, policy, short_work, long_work, private, output):
    if output.exists():
        raise FileExistsError(output)
    started = datetime.now(timezone.utc).isoformat()
    plan, taxonomy = read(plan_path), read(policy)
    ids, labels, assignments, original, inputs = load_development(plan, short_work, long_work, private)
    sampling = plan["composition"]
    if (sampling["repetitions"] != development_composition.REPLICATES
            or sampling["sampling_seed"] != development_composition.SAMPLING_SEED
            or tuple(sampling["normal_counts"]) != development_composition.NORMAL_COUNTS
            or plan["class_pairs"]["min_support_for_summary"] != 5):
        raise ValueError("Analysis settings do not match the registered design")
    pairs = development_pairs.development_pair_report(labels, assignments, taxonomy["allowed_defect_labels"],
                                                      normal_label=taxonomy["good_reference_label"])
    composition = development_composition.analyze_composition(ids, labels, assignments,
                                                              normal_label=taxonomy["good_reference_label"])
    endpoints = {(r["updates"], r["size"], r["seed"], r["fit"], r["normal_count"]): r
                 for r in composition["seed_cells"]}
    for cell in original["cells"]:
        count = len(ids) - composition["defect_count"] if cell["metric"] == "ari" else 0
        row = endpoints[cell["updates"], cell["size"], cell["seed"], cell["fit"], count]
        np.testing.assert_allclose([row[k] for k in ("baseline", "spatial", "delta")],
                                   [cell[k] for k in ("baseline", "spatial", "delta")], rtol=0, atol=1e-12)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp) / "analysis"
        folder.mkdir()
        for name, result in (("composition", composition), ("pairs", pairs)):
            (folder / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
        proof = {"study_id": plan["study_id"], "started_utc": started,
                 "frozen_utc": datetime.now(timezone.utc).isoformat(), "plan_sha256": sha256_file(plan_path),
                 "policy_sha256": sha256_file(policy), "inputs": inputs, "panel_images": len(ids),
                 "assignment_vectors": len(assignments), "endpoint_ari_values": len(original["cells"]) * 2,
                 "code_sha256": {p.name: sha256_file(p) for p in
                                 map(Path, (__file__, development_pairs.__file__, development_composition.__file__))},
                 "files": {p.name: sha256_file(p) for p in folder.iterdir()}}
        (folder / "freeze.json").write_text(json.dumps(proof, indent=2) + "\n")
        folder.rename(output)
    print(f"Sealed diagnostics for {len(ids)} images and {len(assignments)} cluster assignment vectors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan-path", "policy", "short-work", "long-work", "private", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
