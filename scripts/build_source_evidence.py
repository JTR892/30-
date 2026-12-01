"""Catalog checked digital links and unresolved source leads for an audited receipt."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path

from weldstudy.review_tasks import write_json, write_jsonl
from weldstudy.source_survey import SUFFIX, groups_in, read_jsonl


def image_keys(row):
    stem = Path(row["image_path"]).stem.casefold()
    history = row["xml_source_path"].replace("\\", "/").casefold()
    return SUFFIX.sub("", stem), history


def evidence_group(channel, key, files, representative, candidates, number):
    contents = sorted({representative[file] for file in files})
    return {
        "relation_id": f"relation-{number:05d}", "channel": channel, "key": key,
        "source_group_status": "UNVERIFIED", "member_image_ids": sorted(files),
        "contents": contents, "candidate_contents": sum(candidates[c] for c in contents),
    }


def catalog(audit, screening, survey, lineage, gray_order, numbered_family, out):
    root = Path(json.loads((audit / "summary.json").read_text(encoding="utf-8"))["dataset_root"])
    output = out.resolve()
    inputs = (root, audit, screening, survey, lineage, gray_order)
    if any(output.is_relative_to(path.resolve()) for path in inputs):
        raise ValueError("Select a new output directory outside the input trees")
    groups = read_jsonl(screening / "private_reference/content_groups.jsonl")
    if any(group["source_group_status"] != "UNVERIFIED" for group in groups):
        raise ValueError("This catalog expects the receipt with source verification still pending")
    representative = {file: group["representative_image_id"]
                      for group in groups for file in group["member_image_ids"]}
    candidates = {group["representative_image_id"]: group["eligible_candidate"] for group in groups}
    rows = read_jsonl(audit / "images.jsonl")
    if len(rows) != len(representative) or {row["image_id"] for row in rows} != representative.keys():
        raise ValueError("Screened membership differs from the image audit")

    by_history = defaultdict(set)
    joint = defaultdict(set)
    for row in rows:
        stem, history = image_keys(row)
        if history:
            by_history[history].add(row["image_id"])
            joint[history, stem].add(row["image_id"])
    histories_repeated = {key for key, files in by_history.items() if len(files) > 1}
    histories_retained = {key[0] for key, files in joint.items()
                          if key[0] in histories_repeated and files == by_history[key[0]]}
    joint_groups = [(key, files) for key, files in sorted(joint.items())
                    if len({representative[f] for f in files}) > 1]
    relations = [evidence_group("shared_history_and_stem", key, files, representative, candidates, number)
                 for number, (key, files) in enumerate(joint_groups, start=1)]
    seen_numbered = set(json.loads(numbered_family.read_text(encoding="utf-8"))["full_family"])
    ocr_family = [row["relation_id"] for row in relations if set(row["member_image_ids"]) == seen_numbered]
    if len(ocr_family) != 1:
        raise ValueError("Prior visible-number family did not match one recorded family")

    records = read_jsonl(lineage / "files.private.jsonl")
    exact_time = defaultdict(set)
    device_time = defaultdict(set)
    for row in records:
        if row["acquired"]:
            instant = datetime.fromisoformat(row["acquired"]).isoformat()
            exact_time[instant].add(row["image_id"])
            if row["detector"]:
                device_time[row["detector"], instant].add(row["image_id"])
    multiple_time_groups = [(key, files) for key, files in sorted(device_time.items())
                            if len({representative[f] for f in files}) > 1]
    for key, files in multiple_time_groups:
        relations.append(evidence_group("same_device_and_exact_time", key, files, representative,
                                        candidates, len(relations) + 1))

    by_content = defaultdict(list)
    for relation in relations:
        for content in relation["contents"]:
            by_content[content].append(relation["relation_id"])
    prior_similar = read_jsonl(survey / "similarity_queue.jsonl")
    linked_by_similarity = defaultdict(set)
    for row in prior_similar:
        a, b = row["first_image_id"], row["second_image_id"]
        linked_by_similarity[a].add(b)
        linked_by_similarity[b].add(a)

    exact = defaultdict(set)
    for row in read_jsonl(survey / "content_components.jsonl"):
        members = {representative[f] for f in row["member_image_ids"]}
        first = min(members)
        for neighbor in members - {first}:
            exact[first].add(neighbor)
            exact[neighbor].add(first)
    gray = read_jsonl(gray_order / "gray_order_pairs.private.jsonl")
    for row in gray:
        if row["matches"]:
            a, b = row["first_image_id"], row["second_image_id"]
            if a not in candidates or b not in candidates:
                raise ValueError("Gray-order evidence differs from the screened representative set")
            exact[a].add(b)
            exact[b].add(a)
    exact_anchor = {content: min(component) for component in groups_in(exact, candidates)
                    for content in component}

    contents = []
    for group in groups:
        content = group["representative_image_id"]
        contents.append({
            "representative_image_id": content,
            "original_image_ids": sorted(group["member_image_ids"]),
            "eligible_candidate": group["eligible_candidate"],
            "digital_component_anchor": exact_anchor[content],
            "recorded_relation_ids": by_content[content],
            "appearance_lead_neighbors": sorted(linked_by_similarity[content]),
            "physical_source_id": None,
            "source_group_status": "UNVERIFIED",
        })
    stem_groups = [row for row in relations if row["channel"] == "shared_history_and_stem"]
    stems_by_content = defaultdict(set)
    for relation in stem_groups:
        for content in relation["contents"]:
            stems_by_content[content].add(relation["relation_id"])
    priority = []
    for row in prior_similar:
        first, second = row["first_image_id"], row["second_image_id"]
        shared = stems_by_content.get(first, set()) & stems_by_content.get(second, set())
        if shared:
            priority.append({
                "first_image_id": first, "second_image_id": second,
                "shared_relation_ids": sorted(shared),
                "eligible_candidate_ends": candidates[first] + candidates[second],
                "same_frame_correlation": row["same_frame_correlation"],
                "source_group_status": "UNVERIFIED",
            })
    priority.sort(key=lambda row: (row["eligible_candidate_ends"] != 1, -row["same_frame_correlation"],
                                   row["first_image_id"], row["second_image_id"]))
    digital_sizes = Counter(exact_anchor.values())
    report = {
        "original_tiff_members": len(rows), "distinct_contents": len(contents),
        "eligible_candidate_contents": sum(candidates.values()),
        "held_contents": len(contents) - sum(candidates.values()),
        "pixel_duplicate_groups": sum(len(group["member_image_ids"]) > 1 for group in groups),
        "multi_content_digital_components": sum(size > 1 for size in digital_sizes.values()),
        "metadata_historical_path_files": sum(map(len, by_history.values())),
        "repeated_historical_paths": len(histories_repeated),
        "repeated_historical_paths_unchanged_by_adding_stem": len(histories_retained),
        "joint_record_families": len(stem_groups),
        "joint_record_family_size_distribution": Counter(len(row["contents"]) for row in stem_groups),
        "joint_record_content_members": len(stems_by_content),
        "joint_record_candidate_members": sum(candidates[content] for content in stems_by_content),
        "joint_record_mixed_candidate_held_families": sum(
            0 < row["candidate_contents"] < len(row["contents"]) for row in stem_groups),
        "prior_visible_number_families_matched": len(ocr_family),
        "embedded_records": len(records),
        "embedded_records_with_device_and_time": sum(map(len, device_time.values())),
        "repeated_exact_times": sum(len(files) > 1 for files in exact_time.values()),
        "exact_times_with_distinct_contents": sum(len({representative[f] for f in files}) > 1
                                                  for files in exact_time.values()),
        "repeated_device_and_time_keys": sum(len(files) > 1 for files in device_time.values()),
        "device_and_time_keys_with_distinct_contents": len(multiple_time_groups),
        "appearance_lead_pairs": len(prior_similar),
        "appearance_pairs_also_sharing_record_family": len(priority),
        "priority_pairs_by_candidate_ends": Counter(row["eligible_candidate_ends"] for row in priority),
        "priority_distinct_contents": len({row[key] for row in priority for key in ("first_image_id", "second_image_id")}),
        "contents_with_verified_physical_source": 0, "eligible_split_created": False,
    }
    output.mkdir(parents=True)
    write_jsonl(output / "source_evidence.private.jsonl", contents)
    write_jsonl(output / "record_relations.private.jsonl", relations)
    write_jsonl(output / "priority_pairs.private.jsonl", priority)
    write_json(output / "summary.json", report)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "screening", "survey", "lineage", "gray-order", "numbered-family", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    catalog(**vars(parser.parse_args()))
