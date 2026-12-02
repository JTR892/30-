"""Register a budget comparison and reseal the same audited images as the shorter run."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.prepare_fixed_corpus_pilot import prepare
from weldstudy.review_tasks import write_json
from weldstudy.xml_audit import sha256_file


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_budget(plan_path, short_plan, short_work, short_private, audit, screening,
                   candidate_view, policy_path, prior_view, output, evidence):
    plan, original = read(plan_path), read(short_plan)
    old_seal = short_work / "input_seal.json"
    old_outputs = short_work / "run/outputs_frozen.json"
    frozen = read(old_outputs)
    if (plan["reused_conditions"] != {"study_id": original["study_id"], "updates": original["updates"],
                                      "sizes": plan["sizes"]}
            or any(plan[key] != original[key] for key in original.keys() - {"study_id", "purpose", "sizes", "updates"})
            or not set(plan["sizes"]) <= set(original["sizes"]) or plan["updates"] <= original["updates"]):
        raise ValueError("Short and long plans must compare the same cohort, recipes and reporting rules")
    if (frozen["study_id"] != original["study_id"]
            or frozen["locked_inputs"]["plan_sha256"] != sha256_file(short_plan)
            or frozen["locked_inputs"]["input_seal_sha256"] != sha256_file(old_seal)
            or any(sha256_file(short_work / "run" / name) != digest for name, digest in frozen["files"].items())):
        raise ValueError("The shorter run no longer matches its frozen records")
    if output.exists() or (evidence / "registration.json").exists() or (evidence / "prepared").exists():
        raise FileExistsError("Select fresh output and evidence locations for the new comparison")
    evidence.mkdir(parents=True, exist_ok=True)
    reference_hash = read(short_private / "preparation_summary.json")["reference_sha256"]
    write_json(evidence / "registration.json", {
        "registered_utc": datetime.now(timezone.utc).isoformat(), "plan_sha256": sha256_file(plan_path),
        "original_plan_sha256": sha256_file(short_plan), "original_matrix_sha256": sha256_file(old_outputs),
        "original_input_seal_sha256": sha256_file(old_seal),
        "original_metrics_sha256": sha256_file(short_private / "within_corpus_scale_metrics.json"),
        "original_reference_sha256": reference_hash, "verified_prior_files": len(frozen["files"]),
    })

    private = evidence / "prepared"
    prepare(plan_path, audit, screening, candidate_view, policy_path, output, private, prior_view)
    old, new = read(old_seal), read(output / "input_seal.json")
    summary = read(private / "preparation_summary.json")
    if (any(old[key] != new[key] for key in ("manifest_sha256", "array_sha256", "prior_manifest_sha256"))
            or sha256_file(short_work / "view/samples.csv") != new["manifest_sha256"]
            or summary["reference_sha256"] != reference_hash):
        raise ValueError("The two budgets require identical ordered images and reference versions")
    write_json(evidence / "cohort_match.json", {
        "checked_utc": datetime.now(timezone.utc).isoformat(), "matching_ordered_images": len(new["array_sha256"]),
        "original_tiff_files_checked": summary["verified_original_tiff_files"],
        "original_xml_files_checked": summary["verified_original_xml_files"],
        "identical_reference_digest": True, "identical_full_array_digests": True,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan-path", "short-plan", "short-work", "short-private", "audit", "screening",
                 "candidate-view", "policy-path", "prior-view", "output", "evidence"):
        parser.add_argument("--" + name, type=Path, required=True)
    prepare_budget(**vars(parser.parse_args()))
