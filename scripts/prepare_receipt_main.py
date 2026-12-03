"""Allocate RC-M01 from the frozen FC-P04 roles without consulting final reference labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import hmac
from itertools import combinations
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from scripts.check_receipt_pixel_relations import image_digest
from weldstudy.masked_data import FIELDS
from weldstudy.review_tasks import write_json
from weldstudy.xml_audit import sha256_file


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def ordered(items, tag):
    def priority(value):
        return hashlib.sha256(f"RC-M01:{tag}:{value}".encode()).digest(), value
    return sorted(items, key=priority)


def allocate(components, count, calibration_target):
    """Use whole reserve components and never transfer unused training-side members."""
    pools = {}
    eligible = set()
    for row in components:
        anchor = row["anchor"]
        members = set(row["eligible_members"])
        if (anchor in pools or len(members) != len(row["eligible_members"]) or eligible & members
                or not members <= set(row["all_members"])):
            raise ValueError("Duplicate component or inconsistent eligible members")
        pools[anchor] = row
        eligible.update(members)
    train_pool = [s for row in components if row["role"] == "development_linked" for s in row["eligible_members"]]
    reserve = {a: r["eligible_members"] for a, r in pools.items() if r["role"] == "reserve"}
    train = ordered(train_pool, "train")[:count]
    calibration, final = [], []
    for anchor in ordered(reserve, "calibration"):
        dest = calibration if len(calibration) < calibration_target else final
        dest.extend(reserve[anchor])
    if len(train) != count or len(calibration) < calibration_target or not final:
        raise ValueError("Insufficient contents for registered roles")
    return {"train": train, "calibration": sorted(calibration), "final": sorted(final)}


def manifest_ids(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError("Unexpected model-facing manifest columns")
        ids = []
        for row in reader:
            sid = row["sample_id"]
            if row["array_file"] != f"arrays/{sid}.npy":
                raise ValueError("Array name differs from opaque ID")
            ids.append(sid)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate opaque ID in an image manifest")
    return ids


def prepare(plan_path, parent, parent_work, candidate, key, pilot, scale, work, evidence):
    plan = read(plan_path)
    if plan["study_id"] != "RC-M01" or plan["cohort_size"] != 4416 or plan["sizes"] != [1104, 2208, 4416]:
        raise ValueError("Expected registered RC-M01 allocation")
    if (evidence / "allocation.json").exists():
        raise FileExistsError("An allocation has already been frozen")
    ledger = parent / "prepared/component_roles.private.jsonl"
    lock, old_metrics = read(parent_work / "input_seal.json"), read(parent / "metrics.json")
    registry_path = parent / "registration.json"
    registered = read(registry_path)
    if (sha256_file(ledger) != lock["component_ledger_sha256"]
            or sha256_file(parent_work / "input_seal.json") != old_metrics["input_seal_sha256"]
            or sha256_file(registry_path) != lock["registration_sha256"]):
        raise ValueError("Role ledger differs from original evaluated FC-P04 cohort")
    original = registered["inputs_sha256"]
    if sha256_file(candidate / "samples.csv") != original["candidate_manifest"]:
        raise ValueError("Candidate manifest changed")
    components = records(ledger)
    roles = allocate(components, plan["cohort_size"], 736)
    if not set().union(*map(set, roles.values())) <= set(manifest_ids(candidate / "samples.csv")):
        raise ValueError("Selected ID absent from original masked manifest")
    history = set()
    for category, path in (("pilot", pilot), ("scale", scale)):
        if sha256_file(path) != original[category + "_manifest"]:
            raise ValueError("Historical development order changed")
        history.update(manifest_ids(path))
    old_holdout = {s for row in components if row["role"] == "holdout" for s in row["eligible_members"]}
    if (len(history) != 2560 or len(old_holdout) != 2049 or set(lock["array_sha256"]) != old_holdout
            or len(roles["calibration"]) + len(roles["final"]) != 2945):
        raise ValueError("Historical role accounting changed")
    anchor = {i:r["anchor"] for r in components for i in r["eligible_members"]}
    sets = {r:set(x) for r,x in roles.items()}
    groups = {r:{anchor[s] for s in x} for r,x in sets.items()}
    if (not history <= {s for r in components if r["role"] == "development_linked" for s in r["eligible_members"]}
            or any(a & b for a,b in combinations(groups.values(), 2))
            or any(x & old_holdout for x in sets.values())
            or history & (sets["calibration"] | sets["final"])):
        raise ValueError("Cohort isolation failed")
    key_bytes = bytes.fromhex(read(key)["hmac_key_hex"])
    work.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    inputs = {}
    plan_hash = sha256_file(plan_path)
    with TemporaryDirectory(prefix="preparing-", dir=work) as tmp:
        stage = Path(tmp)
        for role, ids in roles.items():
            view = stage / role / "view"
            arrays = view / "arrays"
            arrays.mkdir(parents=True)

            def export(sid):
                src = candidate / "arrays" / (sid + ".npy")
                dest = arrays / src.name
                if src.is_symlink() or not src.is_file():
                    raise ValueError("Expected a local masked array")
                os.link(src, dest)
                arr = np.load(dest, allow_pickle=False)
                if arr.ndim != 2 or arr.dtype != np.uint16:
                    raise ValueError("Expected uint16 monochrome radiograph")
                checksum = image_digest(arr)
                opaque = "s_" + hmac.new(key_bytes, checksum.encode(), hashlib.sha256).hexdigest()[:32]
                if not hmac.compare_digest(opaque, sid):
                    raise ValueError("Masked pixel content differs from its original opaque ID")
                return sha256_file(dest)

            with ThreadPoolExecutor(max_workers=4) as pool:
                digests = dict(zip(ids, pool.map(export, ids), strict=True))
            manifest = view / "samples.csv"
            with manifest.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(FIELDS)
                writer.writerows((s, f"arrays/{s}.npy") for s in ids)
            seal = stage / role / "input_seal.json"
            write_json(seal, {"study_id":plan["study_id"], "role":role, "plan_sha256":plan_hash,
                              "count":len(ids), "manifest_sha256":sha256_file(manifest), "array_sha256":digests,
                              "frozen_utc":datetime.now(timezone.utc).isoformat()})
            inputs[role] = sha256_file(seal)
        for role, ids in roles.items():
            prepared = stage / role
            target = work / role
            if not target.exists():
                prepared.rename(target)
                continue
            # An interrupted publication may have installed a complete role without the final receipt.
            saved = read(target / "input_seal.json")
            fresh = read(prepared / "input_seal.json")
            if (set(saved) != set(fresh)
                    or any(saved[k] != fresh[k] for k in fresh if k != "frozen_utc")
                    or sha256_file(target / "view/samples.csv") != fresh["manifest_sha256"]
                    or set(p.name for p in (target / "view/arrays").iterdir()) != {s + ".npy" for s in ids}
                    or any(sha256_file(target / "view/arrays" / (s + ".npy")) != saved["array_sha256"][s] for s in ids)):
                raise ValueError("Previously staged role differs from the registered allocation")
            inputs[role] = sha256_file(target / "input_seal.json")
    summary = {"study_id":plan["study_id"], "frozen_utc":datetime.now(timezone.utc).isoformat(),
               "plan_sha256":plan_hash, "parent_component_ledger_sha256":sha256_file(ledger),
               "reference_ledger_sha256":original["content_groups"], "input_seal_sha256":inputs,
               "role_counts":{r:len(x) for r,x in sets.items()}, "component_counts":{r:len(x) for r,x in groups.items()},
               "historical_development_in_train":len(history & sets["train"]),
               "strict_development_side_not_sampled":sum(len(r["eligible_members"]) for r in components
                                                        if r["role"] == "development_linked")-len(sets["train"]),
               "old_holdout_excluded":len(old_holdout)}
    with NamedTemporaryFile(mode="w", dir=evidence, encoding="utf-8") as pending:
        json.dump(summary, pending, ensure_ascii=False, indent=2)
        pending.write("\n")
        pending.flush()
        os.link(pending.name, evidence / "allocation.json")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("plan-path", "parent", "parent-work", "candidate", "key", "pilot", "scale", "work", "evidence"):
        parser.add_argument("--"+arg, required=True, type=Path)
    result = prepare(**vars(parser.parse_args()))
    print(json.dumps({k:result[k] for k in ("role_counts","component_counts","historical_development_in_train")}))
