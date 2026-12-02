"""Count same-receipt holdout capacity under recorded relationships, without allocating images."""

import argparse
from collections import defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path

from weldstudy.source_survey import groups_in, read_jsonl


def summarize(graph, nodes, eligible, developed):
    held = []
    touched = set()
    components = 0
    for members in groups_in(graph, nodes):
        components += 1
        if members & developed:
            touched.update(members)
        elif members & eligible:
            held.append(len(members & eligible))
    return {
        "components_in_all_contents": components,
        "all_contents_touching_development": len(touched),
        "additional_eligible_connected_to_development": len((touched & eligible) - developed),
        "unconnected_eligible_contents": sum(held),
        "components_with_at_least_one_unconnected_eligible_content": len(held),
        "largest_residual_eligible_count_in_one_component": max(held, default=0),
    }


def count_capacity(content_groups, source_evidence, pair_evidence, development_manifests):
    by_sample = {}
    eligible = set()
    for row in read_jsonl(content_groups):
        node = row["representative_image_id"]
        by_sample[row["sample_id"]] = node
        if row["eligible_candidate"] and not row["xml_variant_difference"]:
            eligible.add(node)
    nodes = set(by_sample.values())
    developed = set()
    for manifest in development_manifests:
        with manifest.open(encoding="utf-8", newline="") as stream:
            developed.update(by_sample[row["sample_id"]] for row in csv.DictReader(stream))
    if not developed or not developed <= eligible:
        raise ValueError("Development manifests must identify screened eligible contents")

    graph = {v: set() for v in nodes}

    def connect(a, b):
        graph[a].add(b)
        graph[b].add(a)

    families = defaultdict(set)
    seen = set()
    for row in read_jsonl(source_evidence):
        node = row["representative_image_id"]
        seen.add(node)
        if node != row["digital_component_anchor"]:
            connect(node, row["digital_component_anchor"])
        for neighbor in row["appearance_lead_neighbors"]:
            connect(node, neighbor)
        for family in row["recorded_relation_ids"]:
            families[family].add(node)
    if seen != nodes:
        raise ValueError("The source ledger and the screening ledger cover different contents")
    for members in families.values():
        for a, b in combinations(members, 2):
            connect(a, b)

    # Traverse all contents first so an ineligible intermediate can connect two candidates.
    primary = summarize(graph, nodes, eligible, developed)
    clipped = summarize(graph, eligible, eligible, developed)
    pairs = read_jsonl(pair_evidence)
    for row in pairs:
        if "current_name" in row["channels"]:
            connect(row["first_image_id"], row["second_image_id"])
    with_names = summarize(graph, nodes, eligible, developed)
    for row in pairs:
        connect(row["first_image_id"], row["second_image_id"])
    return {
        "full_distinct_contents_graph_n": len(nodes),
        "eligible": len(eligible),
        "known_development_contents": len(developed),
        "nominally_unexposed_strict_eligible": len(eligible - developed),
        "primary": primary,
        "strict_candidates_would_be_missed_if_nonstrict_bridges_removed": (
            clipped["unconnected_eligible_contents"] - primary["unconnected_eligible_contents"]
        ),
        "sensitivity_primary_plus_all_current_name_search_pairs": with_names,
        "sensitivity_primary_plus_all_inspected_pair_candidates": summarize(graph, nodes, eligible, developed),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--content-groups", type=Path, required=True, help="private screening content ledger")
    parser.add_argument("--source-evidence", type=Path, required=True, help="per-content source relation catalog")
    parser.add_argument("--pair-evidence", type=Path, required=True, help="all examined pairs and search channels")
    parser.add_argument("--development-manifests", type=Path, nargs="+", required=True, help="opaque-ID CSV files")
    print(json.dumps(count_capacity(**vars(parser.parse_args())), indent=2))
