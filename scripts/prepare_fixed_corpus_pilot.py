"""Select and seal an image-only cohort from the audited receipt."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from shutil import copyfile

from scripts.check_receipt_pixel_relations import image_digest
from weldstudy.masked_data import FIELDS, MaskedArrayDataset
from weldstudy.prepare import inspect_reference
from weldstudy.review_tasks import write_json, write_jsonl
from weldstudy.source_survey import read_jsonl
from weldstudy.xml_audit import sha256_file


def prepare(plan_path, audit, screening, candidate_view, policy_path, output, private, prior_view=None):
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    root = Path(json.loads((audit / "summary.json").read_text(encoding="utf-8"))["dataset_root"]).resolve()
    outputs = [output.resolve(), private.resolve()]
    inputs = [root, audit.resolve(), screening.resolve(), candidate_view.resolve()]
    if prior_view is not None:
        inputs.append(prior_view.resolve())
    if any(p.is_relative_to(q) for p in outputs for q in inputs):
        raise ValueError("Use new output directories outside the receipt and audited inputs")
    if outputs[0].is_relative_to(outputs[1]) or outputs[1].is_relative_to(outputs[0]):
        raise ValueError("The model directory and private references need distinct trees")

    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    by_image = {row["image_id"]: row for row in read_jsonl(audit / "images.jsonl")}
    groups = read_jsonl(screening / "private_reference/content_groups.jsonl")
    eligible = [g for g in groups if g["eligible_candidate"] and not g["xml_variant_difference"]]
    excluded = set()
    prior_manifest_sha256 = None
    if prior_view is not None:
        prior = MaskedArrayDataset(prior_view)
        excluded = {row["sample_id"] for row in prior.samples}
        if not excluded or not excluded <= {group["sample_id"] for group in eligible}:
            raise ValueError("Prior cohort does not match the audited eligibility pool")
        prior_manifest_sha256 = sha256_file(prior.root / "samples.csv")
    if plan.get("prior_exclusion") and prior_manifest_sha256 is None:
        raise ValueError("The registered design needs its prior cohort manifest")
    available = [group for group in eligible if group["sample_id"] not in excluded]
    seed = plan["sampling_seed"]
    selected = sorted(available, key=lambda g: (
        hashlib.sha256(f"{seed}:{g['sample_id']}".encode()).digest(), g["sample_id"],
    ))[:plan["cohort_size"]]
    if len(selected) != plan["cohort_size"]:
        raise ValueError("Audited candidate pool is smaller than the registered cohort")

    arrays = MaskedArrayDataset(candidate_view)
    by_id = {row["sample_id"]: i for i, row in enumerate(arrays.samples)}
    view = output / "view"
    (view / "arrays").mkdir(parents=True)
    private.mkdir(parents=True)

    def export(group):
        sample = group["sample_id"]
        verified_xml = 0
        members = group["member_image_ids"]
        for ident in members:
            row = by_image[ident]
            label, _, problems = inspect_reference(row, policy)
            if problems or label != group["reference_label"] or row["pixel_sha256"] != group["pixel_sha256"]:
                raise ValueError("Selected reference no longer matches its audited members")
            if sha256_file(root / row["image_path"]) != row["file_sha256"]:
                raise ValueError("A selected TIFF changed since the audit")
            if row["xml_path"]:
                if sha256_file(root / row["xml_path"]) != row["xml_sha256"]:
                    raise ValueError("A selected XML changed since the audit")
                verified_xml += 1
        index = by_id[sample]
        array = arrays[index]
        if image_digest(array) != group["pixel_sha256"]:
            raise ValueError("Masked pixel data differs from the selected image content")
        manifest = arrays.samples[index]
        target = view / manifest["array_file"]
        copyfile(arrays.root / manifest["array_file"], target)
        reference = {"sample_id": sample, "reference_label": group["reference_label"],
                     "member_image_ids": members}
        return manifest, sha256_file(target), reference, (len(members), verified_xml)

    with ThreadPoolExecutor(max_workers=4) as executor:
        exports = list(executor.map(export, selected))
    manifest_file = view / "samples.csv"
    with manifest_file.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(manifest for manifest, _, _, _ in exports)
    refs = private / "references.private.jsonl"
    write_jsonl(refs, (reference for _, _, reference, _ in exports))
    seal = {
        "study_id": plan["study_id"],
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "plan_sha256": sha256_file(plan_path),
        "prior_manifest_sha256": prior_manifest_sha256,
        "manifest_sha256": sha256_file(manifest_file),
        "array_sha256": {manifest["sample_id"]: sha for manifest, sha, _, _ in exports},
    }
    write_json(output / "input_seal.json", seal)
    summary = {
        "study_id": plan["study_id"], "frozen_utc": seal["frozen_utc"],
        "screened_candidate_contents": sum(g["eligible_candidate"] for g in groups),
        "eligible_contents": len(eligible),
        "excluded_earlier_pilot_contents": len(excluded),
        "available_after_prior_exclusion": len(available),
        "excluded_candidate_contents_with_xml_variants": sum(
            g["eligible_candidate"] and g["xml_variant_difference"] for g in groups),
        "eligible_counts": dict(Counter(g["reference_label"] for g in eligible)),
        "selected_contents": len(selected), "verified_original_tiff_files": sum(x[0] for *_, x in exports),
        "verified_original_xml_files": sum(x[1] for *_, x in exports),
        "reference_sha256": sha256_file(refs), "input_seal_sha256": sha256_file(output / "input_seal.json"),
    }
    write_json(private / "preparation_summary.json", summary)
    print(json.dumps({k: summary[k] for k in (
        "study_id", "frozen_utc", "eligible_contents", "available_after_prior_exclusion", "selected_contents",
        "verified_original_tiff_files", "verified_original_xml_files",
    )}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("plan-path", "audit", "screening", "candidate-view", "policy-path", "output", "private"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--prior-view", type=Path)
    prepare(**vars(parser.parse_args()))
