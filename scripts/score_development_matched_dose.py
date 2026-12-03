"""Score sealed FC-P09 native-dose perturbations and paired architecture responses."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from scripts.score_development_occlusion import frozen_scores, read, signs
from weldstudy.xml_audit import sha256_file


METHODS = ("full", "half")
VIEWS = ("whole", "full_target", "full_neighbor", "half_target", "half_neighbor")


def paired_architectures(case_rows):
    settings = defaultdict(dict)
    for case in case_rows:
        setting = (case["updates"], case["size"], case["seed"])
        arm = case["arm"]
        if arm in settings[setting]:
            raise ValueError("Duplicate architecture in a paired setting")
        settings[setting][arm] = case
    rows = []
    for (updates, size, seed), arms in sorted(settings.items()):
        if set(arms) != {"baseline", "spatial"}:
            raise ValueError("Architecture contrast requires both arms")
        row = {"updates": updates, "size": size, "seed": seed}
        for method in METHODS:
            row[method] = (arms["spatial"][method]["target_minus_neighbor"]
                           - arms["baseline"][method]["target_minus_neighbor"])
        rows.append(row)
    result = {"conditions": rows}
    for method in METHODS:
        values = np.array([row[method] for row in rows])
        result[method] = {"paired_settings": len(values), "mean_spatial_minus_baseline": float(values.mean()),
                          "setting_signs": signs(values)}
    return result


def matched_doses(doses):
    result = {}
    for method in METHODS:
        totals, capacities, native_differences = [], [], []
        canvas_target, canvas_neighbor = [], []
        for sample in doses.values():
            target = sample[f"{method}_target"]
            neighbor = sample[f"{method}_neighbor"]
            capacity = min(target["capacity_l1"], neighbor["capacity_l1"])
            budget = capacity if method == "full" else capacity // 2
            if (target["area_pixels"] != neighbor["area_pixels"]
                    or target["native_l1"] != budget or neighbor["native_l1"] != budget
                    or target["planned_l1"] != budget or neighbor["planned_l1"] != budget):
                raise ValueError("Realized regional dose differs from the registered paired integer budget")
            native_differences.append(abs(target["native_l1"] - neighbor["native_l1"]))
            totals.append(budget)
            capacities.append(capacity)
            canvas_target.append(target["canvas_mean_abs"])
            canvas_neighbor.append(neighbor["canvas_mean_abs"])
        differences = np.subtract(canvas_target, canvas_neighbor)
        result[method] = {
            "matched_images": len(totals), "max_abs_within_image_native_l1_difference": max(native_differences),
            "zero_paired_capacity_images": capacities.count(0), "zero_dose_images": totals.count(0),
            "sum_native_l1_per_site": sum(totals),
            "mean_canvas_target_mad": float(np.mean(canvas_target)),
            "mean_canvas_neighbor_mad": float(np.mean(canvas_neighbor)),
            "mean_paired_canvas_target_minus_neighbor": float(differences.mean()),
            "mean_absolute_paired_canvas_difference": float(np.abs(differences).mean()),
            "max_absolute_paired_canvas_difference": float(np.abs(differences).max()),
        }
    return result


def run(plan_path, models, parent_regions, parent_blind, parent_evidence, parent_public, output):
    plan, freeze = read(plan_path), read(models / "freeze.json")
    parent_freeze = sha256_file(parent_evidence / "models/freeze.json")
    parent_record = read(parent_evidence / "verification/scored_aggregate.json")
    if (plan["study_id"] != "FC-P09" or plan["parent"] != "FC-P08"
            or freeze["parent_models_sha256"] != parent_freeze
            or parent_record["models_freeze_sha256"] != parent_freeze
            or sha256_file(parent_public) != parent_record["public_aggregate_sha256"]):
        raise ValueError("Unmatched parent summary or model freeze differs from FC-P08")
    report, doses = frozen_scores(plan_path, models, parent_regions, parent_blind, views=VIEWS, methods=METHODS)
    report["matched_dose"] = matched_doses(doses)
    report["architecture_interaction"] = paired_architectures(report["case_primary"])
    old = read(parent_public)["primary"]["local"]["all"]["target_minus_neighbor"]
    new = report["primary"]["full"]["all"]["target_minus_neighbor"]
    report["unmatched_comparison"] = {"p08_local_delta": old, "matched_full_delta": new,
                                      "matched_full_minus_p08_local": new - old}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan-path", "models", "parent-regions", "parent-blind", "parent-evidence", "parent-public", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
