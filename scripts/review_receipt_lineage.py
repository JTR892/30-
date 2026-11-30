"""Reconcile TIFF history fields and existing pixel evidence in a private ledger."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
from itertools import product
import json
from pathlib import Path, PureWindowsPath
import re
import xml.etree.ElementTree as ET

from PIL import Image

from inventory_receipt_fields import UID_TAGS, embedded_fields, json_lines
from weldstudy.source_survey import SUFFIX


DRIVE_START = re.compile(r"[A-Za-z]:[\\/]")
TIFF_END = re.compile(r"\.tiff?(?=$|[\\/\s])", re.IGNORECASE)
REFERENCE_TAGS = ("0008,2111", "0008,2112", "0008,1140", "0008,9124")


def history_key(value):
    """Lexical comparison only, with Windows separator and case normalization."""
    value = value.strip()
    path = PureWindowsPath(value)
    if (path.is_absolute() and path.suffix.lower() in (".tif", ".tiff")
            and not set(value[2:]) & set('<>:"|?*')):
        return path.as_posix().casefold()
    return None


def history_paths(description):
    """Keep each recognized path candidate, preserving ambiguous descriptions."""
    starts = [match.start() for match in DRIVE_START.finditer(description)]
    paths = []
    for start, end in zip(starts, starts[1:] + [len(description)]):
        segment = description[start:end].strip()
        if end != len(description):
            endings = list(TIFF_END.finditer(segment))
            if len(endings) != 1:
                continue
            segment = segment[:endings[0].end()]
        if history_key(segment):
            paths.append(segment)
    return len(starts), paths


def file_record(row, packet, fields, representative):
    description = fields.get("3002,0004", "")
    marker_count, paths = history_paths(description)
    state = "one_path" if marker_count == 1 and len(paths) == 1 else "unresolved"
    if marker_count > 1:
        state = "multiple_path_markers"
    names = [PureWindowsPath(p).stem.casefold() for p in paths]
    current = Path(row["image_path"]).stem.casefold()
    xml_path = row["xml_source_path"]
    xml_keys = {history_key(p) for p in paths}
    acquired = datetime.strptime(fields["0008,0022"] + fields["0008,0032"], "%Y%m%d%H%M%S.%f")
    return {
        "image_id": row["image_id"], "representative": representative,
        "current_path": row["image_path"], "xml_path_hint": xml_path,
        "embedded_description": description, "paths": paths, "state": state,
        "path_markers": marker_count, "current_stem_matches": current in names,
        "current_family_matches": SUFFIX.sub("", current) in {SUFFIX.sub("", n) for n in names},
        "xml_stem_matches": bool(xml_path) and PureWindowsPath(xml_path).stem.casefold() in names,
        "xml_path_matches": history_key(xml_path) in xml_keys,
        "acquired": acquired.isoformat(), "detector": fields.get("0018,700a", ""),
        "uids": {name: fields.get(code, "") for name, code in UID_TAGS.items()},
        "reference_tags": sorted({node.get("tag", "").lower() for node in ET.fromstring(packet).iter()}
                                 & set(REFERENCE_TAGS)),
        "embedded_size_matches": (fields.get("0028,0010"), fields.get("0028,0011"))
                                 == (str(row["height"]), str(row["width"])),
    }


def collect_files(root, audit, members):
    rows = list(json_lines(audit / "images.jsonl"))
    if {r["image_id"] for r in rows} != members.keys():
        raise ValueError("Image IDs differ between the audit and the screening ledger")
    for row in rows:
        path = root / row["image_path"]
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (row["file_bytes"], row["mtime_ns"]):
            raise ValueError("A TIFF changed since the snapshot")
        with Image.open(path) as im:
            packet = im.tag_v2.get(700)
        if packet:
            kind, fields = embedded_fields(packet)
            if kind != "data-set":
                raise ValueError("Unexpected TIFF tag 700 format in this receipt")
            yield file_record(row, packet, fields, members[row["image_id"]])


def evidence_by_content(files):
    by_rep = defaultdict(list)
    path_contents = defaultdict(set)
    parent_contents = defaultdict(set)
    for row in files:
        representative = row["representative"]
        by_rep[representative].append(row)
        if row["state"] == "one_path":
            key = history_key(row["paths"][0])
            path_contents[key].add(representative)
            parent_contents[PureWindowsPath(key).parent].add(representative)
    return by_rep, path_contents, parent_contents


def compare_pair(first, second):
    """Compare every metadata-bearing duplicate of each endpoint."""
    left = {PureWindowsPath(history_key(row["paths"][0])) for row in first if row["state"] == "one_path"}
    right = {PureWindowsPath(history_key(row["paths"][0])) for row in second if row["state"] == "one_path"}
    parents = any(a.parent == b.parent for a, b in product(left, right))
    clock_gaps = [
        abs((datetime.fromisoformat(a["acquired"]) - datetime.fromisoformat(b["acquired"])).total_seconds())
        for a, b in product(first, second)
        if a["detector"] and a["detector"] == b["detector"]
    ]
    return {
        "two_unambiguous_paths": bool(left and right), "same_full_path": bool(left & right),
        "same_parent": parents,
        "same_stem_in_same_parent": any(a.parent == b.parent and a.stem == b.stem
                                        for a, b in product(left, right)),
        "same_known_suffix_family_in_same_parent": any(
            a.parent == b.parent and SUFFIX.sub("", a.stem) == SUFFIX.sub("", b.stem)
            for a, b in product(left, right)),
        "same_detector": bool(clock_gaps),
        "min_same_detector_clock_gap_s": min(clock_gaps, default=None),
        "same_uid": {
            level: any(a["uids"][level] and a["uids"][level] == b["uids"][level]
                       for a, b in product(first, second))
            for level in UID_TAGS
        },
    }


def groups_in(graph, nodes):
    remaining = set(nodes)
    for first in sorted(remaining):
        if first not in remaining:
            continue
        remaining.remove(first)
        group = {first}
        waiting = [first]
        while waiting:
            for neighbor in graph[waiting.pop()] & remaining:
                group.add(neighbor)
                remaining.remove(neighbor)
                waiting.append(neighbor)
        yield group


def review_pairs(survey, by_rep, candidate):
    pairs = []
    graph = defaultdict(set)
    for edge in json_lines(survey / "similarity_queue.jsonl"):
        a, b = edge["first_image_id"], edge["second_image_id"]
        scope = f"{int(candidate[a]) + int(candidate[b])}_candidate_ends"
        metadata_ends = int(a in by_rep) + int(b in by_rep)
        pairs.append({**edge, "scope": scope, "metadata_ends": metadata_ends,
                      "comparisons": compare_pair(by_rep.get(a, ()), by_rep.get(b, ())),
                      "relation_status": "unresolved"})
        graph[a].add(b)
        graph[b].add(a)
    # First in the ledger are pairs that have two records and cross the eligibility boundary.
    pairs.sort(key=lambda p: (p["metadata_ends"] != 2, p["scope"] != "1_candidate_ends",
                              p["first_image_id"], p["second_image_id"]))
    return pairs, graph


def summarize_pairs(pairs):
    summary = defaultdict(Counter)
    for pair in pairs:
        scope = f'{pair["scope"]}/{pair["metadata_ends"]}_metadata_ends'
        row = summary[scope]
        row["pairs"] += 1
        for field, value in pair["comparisons"].items():
            if isinstance(value, bool):
                row[field] += int(value)
            elif field == "same_uid":
                for level, same in value.items():
                    row[f"same_{level}_uid"] += int(bool(same))
    return dict(summary)


def dump_lines(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def review(audit, screening, survey, out):
    root = Path(json.loads((audit / "summary.json").read_text())["dataset_root"]).resolve()
    out = out.resolve()
    if any(out.is_relative_to(directory.resolve()) for directory in (root, audit, screening, survey)):
        raise ValueError("Place the lineage review outside the original and audit input trees")
    groups = list(json_lines(screening / "private_reference" / "content_groups.jsonl"))
    members = {member: g["representative_image_id"] for g in groups for member in g["member_image_ids"]}
    candidate = {g["representative_image_id"]: g["eligible_candidate"] for g in groups}
    files = list(collect_files(root, audit, members))
    xml_keys = {key for row in json_lines(audit / "xml_records.jsonl")
                if (key := history_key(row["source_path"]))}
    by_rep, paths, parents = evidence_by_content(files)
    pairs, graph = review_pairs(survey, by_rep, candidate)
    component_leads = []
    for component in groups_in(graph, graph.keys()):
        eligible = {member for member in component if candidate[member]}
        pieces = list(groups_in(graph, eligible))
        component_leads.append({
            "members": sorted(component), "candidate_only_pieces": [sorted(p) for p in pieces],
            "held_connects_separate_candidate_pieces": len(pieces) > 1,
        })
    bridge_rows = [row for row in component_leads if row["held_connects_separate_candidate_pieces"]]

    summary = {
        "audited_tiff_files": len(members), "distinct_contents": len(candidate),
        "candidate_contents": sum(candidate.values()),
        "metadata_files": len(files), "metadata_contents": len(by_rep),
        "metadata_candidate_contents": sum(candidate[rep] for rep in by_rep),
        "history_state": dict(Counter(row["state"] for row in files)),
        "multiple_marker_rows_with_two_candidates": sum(
            row["state"] == "multiple_path_markers" and len(row["paths"]) == 2 for row in files),
        "xml_path_populated": sum(bool(row["xml_path_hint"]) for row in files),
        "files_matching_any_xml_history_path": sum(
            any(history_key(path) in xml_keys for path in row["paths"]) for row in files),
        "file_comparison_matches": {
            key: sum(row[key] for row in files) for key in
            ("current_stem_matches", "current_family_matches", "xml_stem_matches",
             "xml_path_matches", "embedded_size_matches")
        },
        "embedded_reference_tag_files": {tag: sum(tag in row["reference_tags"] for row in files)
                                         for tag in REFERENCE_TAGS},
        "normalized_single_paths": len(paths),
        "paths_with_distinct_contents": sum(len(group) > 1 for group in paths.values()),
        "parent_strings": len(parents),
        "parents_with_distinct_contents": sum(len(group) > 1 for group in parents.values()),
        "largest_parent_content_count": max(map(len, parents.values()), default=0),
        "pairs": len(pairs), "pair_comparisons": summarize_pairs(pairs),
        "lead_contents": len(graph), "lead_components": len(component_leads),
        "mixed_lead_components": sum(0 < len({i for i in r["members"] if candidate[i]}) < len(r["members"])
                                     for r in component_leads),
        "components_joined_via_held_leads": len(bridge_rows),
        "candidate_contents_in_components_joined_via_held": sum(
            sum(map(len, r["candidate_only_pieces"])) for r in bridge_rows),
    }
    out.mkdir(parents=True)
    dump_lines(out / "files.private.jsonl", files)
    dump_lines(out / "pairs.private.jsonl", pairs)
    dump_lines(out / "lead_components.private.jsonl", component_leads)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "screening", "survey", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    review(args.audit, args.screening, args.survey, args.out)


if __name__ == "__main__":
    main()
