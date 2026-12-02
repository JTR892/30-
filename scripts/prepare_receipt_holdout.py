"""Allocate entire recorded relation components and seal their eligible images for inference."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
from PIL import Image

from scripts.check_receipt_pixel_relations import image_digest
from weldstudy.masked_data import FIELDS, MaskedArrayDataset
from weldstudy.prepare import inspect_reference
from weldstudy.review_tasks import write_json, write_jsonl
from weldstudy.source_survey import groups_in, read_jsonl
from weldstudy.xml_audit import sha256_file


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_development(work):
    seal = read(work / "input_seal.json")
    manifest = work / "view/samples.csv"
    if seal["manifest_sha256"] != sha256_file(manifest):
        raise ValueError("Development image list differs from its seal")
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = {row["sample_id"] for row in rows}
    if ids != seal["array_sha256"].keys() or len(ids) != len(rows):
        raise ValueError("Development cohort membership differs from its frozen set")
    return ids


def allocate(groups, evidence, pairs, developed, seed, target):
    by_rep = {r["representative_image_id"]: r["sample_id"] for r in groups}
    graph = {s: set() for s in by_rep.values()}
    if len(graph) != len(groups) or len(by_rep) != len(groups):
        raise ValueError("The content ledger requires distinct representative and opaque IDs")
    eligible = {r["sample_id"] for r in groups if r["eligible_candidate"] and not r["xml_variant_difference"]}
    if not developed or not developed <= eligible:
        raise ValueError("Development contains a content outside the frozen strict pool")

    def connect(first, second):
        a, b = by_rep[first], by_rep[second]
        if a != b:
            graph[a].add(b)
            graph[b].add(a)

    families = defaultdict(list)
    seen = set()
    for row in evidence:
        node = row["representative_image_id"]
        seen.add(node)
        connect(node, row["digital_component_anchor"])
        for neighbor in row["appearance_lead_neighbors"]:
            connect(node, neighbor)
        for family in row["recorded_relation_ids"]:
            families[family].append(node)
    if seen != by_rep.keys() or len(seen) != len(evidence):
        raise ValueError("Per-content relation coverage differs from the full ledger")
    for members in families.values():
        for a, b in combinations(members, 2):
            connect(a, b)
    for row in pairs:
        connect(row["first_image_id"], row["second_image_id"])

    records = []
    for members in groups_in(graph, graph):
        strict = sorted(eligible & members)
        role = "development_linked" if members & developed else "reserve" if strict else "ineligible"
        records.append({"anchor": min(members), "role": role, "all_members": sorted(members),
                        "eligible_members": strict})
    candidates = [r for r in records if r["role"] == "reserve"]

    def rank(record):
        anchor = record["anchor"]
        return hashlib.sha256(f"{seed}:{anchor}".encode("utf-8")).digest(), anchor

    selected = []
    for record in sorted(candidates, key=rank):
        if len(selected) >= target:
            break
        record["role"] = "holdout"
        selected.extend(record["eligible_members"])
    if target < 1 or len(selected) < target:
        raise ValueError("Holdout target exceeds the available population")
    return sorted(selected), records, sum(map(len, graph.values())) // 2


def prepare(plan, registration, audit, screening, candidate_view, policy, source_evidence,
            pair_evidence, pilot_work, scale_work, budget_work, output, private):
    design, lock = read(plan), read(registration)
    root = Path(read(audit / "summary.json")["dataset_root"]).resolve()
    ledger = screening / "private_reference/content_groups.jsonl"
    inputs = {"content_groups": ledger, "source_evidence": source_evidence, "pair_evidence": pair_evidence,
              "policy": policy, "audit_images": audit / "images.jsonl", "candidate_manifest": candidate_view / "samples.csv",
              "pilot_manifest": pilot_work / "view/samples.csv", "scale_manifest": scale_work / "view/samples.csv"}
    if (lock["study_id"] != design["study_id"] or lock["plan_sha256"] != sha256_file(plan)
            or lock["inputs_sha256"] != {name: sha256_file(path) for name, path in inputs.items()}):
        raise ValueError("Allocation inputs differ from registration")
    for work in (scale_work, budget_work):
        seal = read(work / "input_seal.json")
        frozen = work / "run/outputs_frozen.json"
        expected = lock["parents"][seal["study_id"]]
        if (expected["matrix_sha256"] != sha256_file(frozen)
                or expected["input_seal_sha256"] != sha256_file(work / "input_seal.json")
                or expected["plan_sha256"] != seal["plan_sha256"]
                or not (expected["frozen_utc"] == read(frozen)["frozen_utc"] < lock["registered_utc"])):
            raise ValueError("Prior model set differs from registration")
    pilot, scale = verify_development(pilot_work), verify_development(scale_work)
    if pilot & scale or verify_development(budget_work) != scale:
        raise ValueError("Development exposure differs from registered cohorts")

    work_paths = (output.resolve(), private.resolve())
    source_paths = (root, audit, screening, candidate_view, pilot_work, scale_work, budget_work,
                    source_evidence.parent, pair_evidence.parent)
    if (any(p.is_relative_to(i.resolve()) for p in work_paths for i in source_paths)
            or work_paths[0].is_relative_to(work_paths[1]) or work_paths[1].is_relative_to(work_paths[0])):
        raise ValueError("Use distinct output and reference directories outside all inputs")
    if private.exists() or (output / "view").exists() or (output / "input_seal.json").exists():
        raise FileExistsError("Choose fresh output paths before registering this allocation")
    groups = read_jsonl(ledger)
    pair_rows = read_jsonl(pair_evidence)
    developed = pilot | scale
    selected, roles, edges = allocate(groups, read_jsonl(source_evidence), pair_rows, developed,
                                      design["allocation_seed"], design["target_count"])

    by_sample = {r["sample_id"]: r for r in groups}
    by_image = {r["image_id"]: r for r in read_jsonl(inputs["audit_images"])}
    policy_data = read(policy)
    cache = MaskedArrayDataset(candidate_view)
    manifest_rows = {r["sample_id"]: r for r in cache.samples}
    view = output / "view"
    (view / "arrays").mkdir(parents=True)
    private.mkdir(parents=True)
    role_file = private / "component_roles.private.jsonl"
    write_jsonl(role_file, roles)

    def export(sample):
        group = by_sample[sample]
        row = manifest_rows[sample]
        target = view / row["array_file"]
        copyfile(cache.root / row["array_file"], target)
        pixels = np.load(target, allow_pickle=False)
        if pixels.ndim != 2 or pixels.dtype != np.uint16 or image_digest(pixels) != group["pixel_sha256"]:
            raise ValueError("Model-facing pixels differ from audited content")
        xml_count = 0
        for ident in group["member_image_ids"]:
            member = by_image[ident]
            label, _, problems = inspect_reference(member, policy_data)
            if problems or label != group["reference_label"] or member["pixel_sha256"] != group["pixel_sha256"]:
                raise ValueError("A selected member differs from its screened reference")
            tiff = root / member["image_path"]
            if sha256_file(tiff) != member["file_sha256"]:
                raise ValueError("A selected TIFF changed since the audit")
            with Image.open(tiff) as image:
                if not np.array_equal(np.asarray(image), pixels):
                    raise ValueError("Decoded source differs from the model-facing array")
            if member["xml_path"]:
                if sha256_file(root / member["xml_path"]) != member["xml_sha256"]:
                    raise ValueError("A selected XML changed since the audit")
                xml_count += 1
        return sha256_file(target), len(group["member_image_ids"]), xml_count

    with ThreadPoolExecutor(max_workers=4) as pool:
        exports = list(pool.map(export, selected))
    manifest = view / "samples.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(manifest_rows[s] for s in selected)
    refs = private / "references.private.jsonl"
    write_jsonl(refs, ({"sample_id": s, "reference_label": by_sample[s]["reference_label"]} for s in selected))
    common = {"study_id": design["study_id"], "frozen_utc": datetime.now(timezone.utc).isoformat(),
              "registration_sha256": sha256_file(registration), "plan_sha256": sha256_file(plan),
              "component_ledger_sha256": sha256_file(role_file), "reference_sha256": sha256_file(refs)}
    seal_path = output / "input_seal.json"
    write_json(seal_path, {**common, "count": len(selected), "manifest_sha256": sha256_file(manifest),
                           "array_sha256": {s: v[0] for s, v in zip(selected, exports)}})
    stats = {"eligible_contents": sum(len(r["eligible_members"]) for r in roles), "all_contents": len(groups),
             "all_components": len(roles), "development_contents": len(developed), "relation_edges": edges,
             "investigated_pair_records": len(pair_rows), "original_tiffs_verified": sum(x[1] for x in exports),
             "original_xmls_verified": sum(x[2] for x in exports)}
    for role in ("development_linked", "holdout", "reserve", "ineligible"):
        rows = [r for r in roles if r["role"] == role]
        stats[role + "_components"] = len(rows)
        stats[role + "_contents"] = sum(len(r["eligible_members"]) for r in rows)
    write_json(private / "allocation.json", {**common, **stats, "input_seal_sha256": sha256_file(seal_path)})
    print(json.dumps(stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "registration", "audit", "screening", "candidate-view", "policy", "source-evidence",
                 "pair-evidence", "pilot-work", "scale-work", "budget-work", "output", "private"):
        parser.add_argument("--" + name, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
