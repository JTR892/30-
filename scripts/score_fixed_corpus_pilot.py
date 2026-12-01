"""Compare frozen fixed-cohort assignments with their private reference labels."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from weldstudy.evaluation import clustering_metrics
from weldstudy.review_tasks import write_json
from weldstudy.source_survey import read_jsonl
from weldstudy.xml_audit import sha256_file


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def score(plan_path, policy_path, work, private):
    output = private / "within_corpus_metrics.json"
    if output.exists():
        raise FileExistsError(output)
    plan = read(plan_path)
    out = work / "run"
    inputs = read(work / "input_seal.json")
    frozen = read(out / "outputs_frozen.json")
    preparation = read(private / "preparation_summary.json")
    access = read(private / "access_verification.json")
    training = read(out / "training_summary.json")
    if not (inputs["frozen_utc"] < access["checked_utc"] <= training["started_utc"] < frozen["frozen_utc"]):
        raise ValueError("The evidence is out of order for post-freeze comparison")
    lock = sha256_file(work / "input_seal.json")
    if (frozen["plan_sha256"] != sha256_file(plan_path) or frozen["input_seal_sha256"] != lock
            or preparation["input_seal_sha256"] != lock or access["input_seal_sha256"] != lock):
        raise ValueError("Frozen outputs do not match the selected cohort")
    expected_files = {"baseline.pt", "spatial.pt", "baseline_clusters.npz", "spatial_clusters.npz",
                      "training_summary.json"}
    if set(frozen["files"]) != expected_files or any(
            sha256_file(out / name) != sha for name, sha in frozen["files"].items()):
        raise ValueError("A planned output is missing or differs from its frozen digest")

    cohort_ids = None
    assignments_by_model = {}
    for name in ("baseline", "spatial"):
        with np.load(out / f"{name}_clusters.npz", allow_pickle=False) as result:
            ids = result["sample_ids"].tolist()
            features = result["features"].astype(np.float64)
            assignments = result["assignments"].copy()
            centers = result["centers"].astype(np.float64)
        if (len(ids) != plan["cohort_size"] or len(set(ids)) != len(ids) or set(ids) != inputs["array_sha256"].keys()
                or (cohort_ids is not None and ids != cohort_ids)):
            raise ValueError("Paired outputs differ from the ordered, sealed cohort")
        distances = np.square(features[:, None, :] - centers[None, :, :]).sum(axis=-1)
        np.testing.assert_array_equal(assignments, distances.argmin(axis=1))
        np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1, atol=1e-6)
        cohort_ids = ids
        assignments_by_model[name] = assignments

    opened = datetime.now(timezone.utc).isoformat()
    refs = private / "references.private.jsonl"
    if sha256_file(refs) != preparation["reference_sha256"]:
        raise ValueError("Private references differ from the pre-training selection")
    records = read_jsonl(refs)
    reference = {row["sample_id"]: row["reference_label"] for row in records}
    if len(reference) != len(records) or reference.keys() != set(cohort_ids):
        raise ValueError("Each cohort image needs one recorded reference")
    labels = [reference[sample] for sample in cohort_ids]
    policy = read(policy_path)
    normal = policy["good_reference_label"]
    class_order = [normal, *policy["allowed_defect_labels"]]
    if len(class_order) != plan["k"]:
        raise ValueError("Reference vocabulary differs from the disclosed value of K")
    metrics = {name: clustering_metrics(labels, assignments, class_order=class_order, normal_class=normal)
               for name, assignments in assignments_by_model.items()}
    report = {"study_id": plan["study_id"], "scope": "descriptive_on_training_and_center_fit_cohort",
              "outputs_frozen_utc": frozen["frozen_utc"], "reference_opened_utc": opened,
              "reference_counts": dict(Counter(labels)), "metrics": metrics}
    write_json(output, report)
    print(json.dumps({"reference_counts": report["reference_counts"],
                      "overall_ari": {name: value["overall"]["ari"] for name, value in metrics.items()}},
                     ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("plan-path", "policy-path", "work", "private"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    score(**vars(parser.parse_args()))
