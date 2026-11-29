"""Independently reconcile source-search coverage and review similarity leads."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from math import comb
from pathlib import Path
import random
import re

import numpy as np
from PIL import Image


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def verify(audit, screening, result, out):
    root = Path(json.loads((audit / "summary.json").read_text())["dataset_root"]).resolve()
    out = out.resolve()
    if any(out == source or source in out.parents for source in (root, audit.resolve(), screening.resolve(), result.resolve())):
        raise ValueError("Use a separate review directory outside the input trees")
    out.mkdir(parents=True)
    summary = json.loads((result / "summary.json").read_text())
    rows = {row["image_id"]: row for row in read_jsonl(audit / "images.jsonl")}
    groups = read_jsonl(screening / "private_reference/content_groups.jsonl")
    study_pool = {row["representative_image_id"]: row["eligible_candidate"] for row in groups}
    representative = {i: group["representative_image_id"] for group in groups for i in group["member_image_ids"]}
    if set(representative) != set(rows) or (len(rows), len(groups)) != (summary["files"], summary["distinct_contents"]):
        raise AssertionError("Source intake does not reconcile")
    by_pair = {(row["first_image_id"], row["second_image_id"]): row for row in read_jsonl(result / "pair_evidence.jsonl")}
    if len(by_pair) != summary["examined_pairs"] or any(a >= b for a, b in by_pair):
        raise AssertionError("Pair evidence must list each pair once")

    fam = {channel: defaultdict(set) for channel in ("current_name", "historical_xml_path")}
    for key, row in rows.items():
        name = Path(row["image_path"]).stem.casefold()
        for suffix in ("_0_0", "_0_1", "_1_0", "_1_1", "_2_0"):
            if name.endswith(suffix):
                name = name[:-4]
                break
        fam["current_name"][name].add(representative[key])
        path = row["xml_source_path"].casefold()
        if path:
            fam["historical_xml_path"][re.sub(r"\\", "/", path)].add(representative[key])
    for channel, families in fam.items():
        expected = {pair for ids in families.values() for pair in combinations(sorted(ids), 2)}
        observed = {pair for pair, row in by_pair.items() if channel in row["channels"]}
        if expected != observed or len(observed) != summary["family_search"][channel]["distinct_content_pairs"]:
            raise AssertionError(f"Missing or extra {channel} pair")

    freq = Counter(int(row["dhash"], 16) for row in groups)
    hashes = sorted(freq)
    words = np.array(hashes, dtype=np.uint64)
    weights = np.array([freq[word] for word in hashes], dtype=np.int64)
    radius = len(summary["dhash_distance_pair_counts"]) - 1
    counts = [sum(comb(value, 2) for value in freq.values())] + [0] * radius
    # Use unique hash values with multiplicities, distinct from the per-content search.
    for i, word in enumerate(words):
        distance = np.bitwise_count(word ^ words[i + 1:])
        for d in range(1, len(counts)):
            counts[d] += int(weights[i] * weights[i + 1:][distance == d].sum())
    if counts != summary["dhash_distance_pair_counts"]:
        raise AssertionError("Independent Hamming pair counts differ")
    chosen = {pair for pair, row in by_pair.items() if "nearest_dhash" in row["channels"]}
    if len(chosen) != summary["dhash_selected_pairs"]:
        raise AssertionError("Selected dHash pair count differs")
    rng = random.Random(20261130)
    sample = rng.sample(sorted(study_pool), min(len(study_pool), 128))
    for i in sample:
        a = rows[i]
        value = int(a["dhash"], 16)
        best = min(((value ^ int(rows[j]["dhash"], 16)).bit_count(),
                    abs(a["width"] - rows[j]["width"]) + abs(a["height"] - rows[j]["height"]), j)
                   for j in study_pool if j != i)
        if best[0] <= radius and tuple(sorted((i, best[2]))) not in chosen:
            raise AssertionError("A nearest dHash neighbor was omitted")

    positive = {pair: row["overlap_b_origin_y_x_area"] for pair, row in by_pair.items() if row["overlap_b_origin_y_x_area"]}
    if len(positive) != summary["exact_distinct_content_links"]:
        raise AssertionError("Exact relation count differs")
    expected_components = {frozenset(group["member_image_ids"]) for group in groups}
    components = read_jsonl(result / "content_components.jsonl")
    observed_components = {frozenset(row["member_image_ids"]) for row in components}
    if len(components) != len(observed_components) or sum(map(len, observed_components)) != len(rows):
        raise AssertionError("Component records must cover one copy of each source ID")
    if set().union(*observed_components) != set(rows) or (not positive and observed_components != expected_components):
        raise AssertionError("Component membership differs")
    component_of = {i: key for key, comp in enumerate(components) for i in comp["member_image_ids"]}
    if any(len({component_of[i] for i in group}) != 1 for group in expected_components):
        raise AssertionError("An exact pixel group was split")
    if any(component_of[a] != component_of[b] for a, b in positive):
        raise AssertionError("An exact overlap relation was split")

    queue = {(row["first_image_id"], row["second_image_id"]): row for row in read_jsonl(result / "similarity_queue.jsonl")}
    expected_queue = {pair for pair, row in by_pair.items() if pair not in positive
                      and row["same_frame_correlation"] is not None
                      and row["same_frame_correlation"] >= summary["similarity_threshold"]}
    if len(queue) != summary["similarity_queue_pairs"] or set(queue) != expected_queue:
        raise AssertionError("Similarity queue does not match the stated predicate")

    def load(image_id):
        with Image.open(root / rows[image_id]["image_path"]) as image:
            return np.array(image)

    def review(pair):
        a, b = map(load, pair)
        x = a[::8, ::8].ravel().astype(np.float64)
        y = b[::8, ::8].ravel().astype(np.float64)
        error = abs(float(np.corrcoef(x, y)[0, 1]) - queue[pair]["same_frame_correlation"])
        if not error <= 1e-12:
            raise AssertionError("Correlation is not reproduced")
        x, y = a.ravel().astype(np.int64), b.ravel().astype(np.int64)
        lo, hi = x.argmin(), x.argmax()
        dx, dy = x[hi] - x[lo], y[hi] - y[lo]
        affine = bool(dx > 0 and dy > 0 and np.array_equal((y - y[lo]) * dx, (x - x[lo]) * dy))
        return error, affine

    affine = []
    max_error = 0.0
    with ThreadPoolExecutor(max_workers=6) as pool:
        for pair, (error, matches) in zip(queue, pool.map(review, queue)):
            max_error = max(max_error, error)
            if matches:
                affine.append(queue[pair])
    for (i, j), (dy, dx, area) in positive.items():
        a, b = load(i), load(j)
        hi, wi = a.shape
        hj, wj = b.shape
        ys, ye = max(0, dy), min(hi, dy + hj)
        xs, xe = max(0, dx), min(wi, dx + wj)
        if area != (ye - ys) * (xe - xs) or not np.array_equal(a[ys:ye, xs:xe], b[ys - dy:ye - dy, xs - dx:xe - dx]):
            raise AssertionError("Stored overlap does not match the original pixels")

    endpoints = {i for pair in by_pair for i in pair}
    report = {"files_checked_against_component_ledger": len(rows), "pair_records_checked": len(by_pair),
              "dhash_distance_pair_counts": counts, "nearest_queries_rechecked": len(sample),
              "same_frame_similarity_pairs_rechecked": len(queue), "max_correlation_abs_difference": max_error,
              "full_frame_positive_affine_matches": len(affine),
              "similarity_pairs_mixed": sum(study_pool[a] != study_pool[b] for a, b in queue),
              "candidate_contents_in_examined_pairs": sum(study_pool[i] for i in endpoints),
              "held_contents_in_examined_pairs": sum(not study_pool[i] for i in endpoints),
              "unverified_component_records": sum(row["source_group_status"] == "UNVERIFIED" for row in components)}
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (out / "same_frame_affine_leads.jsonl").write_text("".join(json.dumps(row) + "\n" for row in affine))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "screening", "result", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    verify(args.audit, args.screening, args.result, args.out)


if __name__ == "__main__":
    main()
