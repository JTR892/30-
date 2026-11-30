"""Recheck exact transformed image relationships in one audited receipt."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from PIL import Image

from weldstudy.masked_data import MaskedArrayDataset
from weldstudy.source_survey import exact_overlap, read_jsonl


def orientations(pixels):
    for prefix, base in (("", pixels), ("transpose_", pixels.T)):
        yield prefix + "identity", base
        yield prefix + "left_right", base[:, ::-1]
        yield prefix + "top_bottom", base[::-1, :]
        yield prefix + "both", base[::-1, ::-1]


def grid_indices(length, partitions):
    indices = {(length - 1) * i // partitions for i in range(partitions + 1)}
    return sorted(indices | {length - 1 - index for index in indices})


def sample_ratios(pixels, low, span, partitions):
    anchors = [grid_indices(size, partitions) for size in pixels.shape]
    sample = pixels[np.ix_(*anchors)] - low
    # Include the full range, so a locally flat grid still has a defined scale.
    common = int(np.gcd.reduce(sample, axis=None, initial=span))
    return (sample // common).astype("<u2"), span // common


def keys(pixels):
    """Two necessary conditions for an exact positive affine relation on the full grid."""
    low, high = int(pixels.min()), int(pixels.max())
    if high == low:
        return None
    first, first_range = sample_ratios(pixels, low, high - low, 8)
    second, second_range = sample_ratios(pixels, low, high - low, 7)
    shape = tuple(sorted(pixels.shape))
    canonical = min((view.shape, view.tobytes()) for _, view in orientations(first))
    orderless = np.sort(second, axis=None).tobytes()
    return (shape, first_range, canonical), (shape, second_range, orderless)


def full_matches(first, second):
    low_a, high_a = int(first.min()), int(first.max())
    low_b, high_b = int(second.min()), int(second.max())
    if high_a == low_a or high_b == low_b:
        return []
    # The largest product is 65535**2, which fits uint32.
    left = (first.astype(np.uint32) - low_a) * (high_b - low_b)
    right = (second.astype(np.uint32) - low_b) * (high_a - low_a)
    return [
        {"orientation": name, "same_intensities": (low_a, high_a) == (low_b, high_b)}
        for name, view in orientations(right)
        if left.shape == view.shape and np.array_equal(left, view)
    ]


def image_digest(pixels):
    signature = hashlib.sha256(json.dumps([0, pixels.shape, pixels.dtype.str],
                                         separators=(",", ":")).encode())
    signature.update(pixels.tobytes(order="C"))
    return signature.hexdigest()


def validate_model_cache(model_view, groups, workers):
    dataset = MaskedArrayDataset(model_view)
    expected = {g["sample_id"]: g["pixel_sha256"] for g in groups if g["eligible_candidate"]}
    ids = [r["sample_id"] for r in dataset.samples]
    if set(ids) != expected.keys():
        raise ValueError("Model view IDs differ from the audited candidate ledger")

    def compare(index):
        return image_digest(dataset[index]) == expected[ids[index]]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        mismatches = sum(not ok for ok in pool.map(compare, range(len(ids))))
    return {"arrays_redecoded": len(ids), "pixel_mismatches": mismatches}


def candidate_pairs(buckets):
    return {pair for members in buckets.values() if len(members) > 1
            for pair in combinations(sorted(members), 2)}


def priority_pairs(lineage):
    components = read_jsonl(lineage / "lead_components.private.jsonl")
    bridge = {member: i for i, row in enumerate(components)
              if row["held_connects_separate_candidate_pieces"] for member in row["members"]}
    selected = {}
    for row in read_jsonl(lineage / "pairs.private.jsonl"):
        a, b = row["first_image_id"], row["second_image_id"]
        fields = row["comparisons"]
        reasons = []
        if a in bridge and bridge[a] == bridge.get(b):
            reasons.append("component_joined_through_held")
        if row["metadata_ends"] == 2 and fields["two_unambiguous_paths"] and not fields["same_parent"]:
            reasons.append("different_embedded_parents")
        if reasons:
            selected[a, b] = reasons
    return selected


def audited_coverage(groups, rows, lineage):
    embedded = {row["representative"] for row in read_jsonl(lineage / "files.private.jsonl")}
    labels = defaultdict(Counter)
    geometry = defaultdict(list)
    for group in groups:
        if group["eligible_candidate"]:
            rep = group["representative_image_id"]
            status = "with_record" if rep in embedded else "without_record"
            labels[group["reference_label"]][status] += 1
            row = rows[rep]
            geometry[status].append((row["height"], row["width"]))
    return {
        "reference_counts_by_metadata": dict(labels),
        "geometry_by_metadata": {
            status: {"content_count": len(shapes), "distinct_shapes": len(set(shapes)),
                     "median_pixel_area": float(np.median([h * w for h, w in shapes]))}
            for status, shapes in geometry.items()
        },
    }


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def review(audit, screening, lineage, model_view, out, workers):
    root = Path(json.loads((audit / "summary.json").read_text())["dataset_root"]).resolve()
    out = out.resolve()
    if any(out.is_relative_to(p.resolve()) for p in (root, audit, screening, lineage, model_view)):
        raise ValueError("Use a new output directory outside the input trees")
    out.mkdir(parents=True)
    rows = {r["image_id"]: r for r in read_jsonl(audit / "images.jsonl")}
    groups = read_jsonl(screening / "private_reference/content_groups.jsonl")
    if {i for group in groups for i in group["member_image_ids"]} != rows.keys():
        raise ValueError("Audit and screening member sets differ")
    representatives = sorted(g["representative_image_id"] for g in groups)

    def load(image_id):
        row = rows[image_id]
        with Image.open(root / row["image_path"]) as image:
            pixels = np.array(image)
        if (pixels.ndim != 2 or pixels.dtype != np.uint16
                or image_digest(pixels) != row["pixel_sha256"]):
            raise ValueError("Source pixels differ from the audited uint16 snapshot")
        return pixels

    def image_keys(image_id):
        return keys(load(image_id))

    buckets = defaultdict(list)
    other_buckets = defaultdict(list)
    flat = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for count, (image_id, result) in enumerate(
                zip(representatives, pool.map(image_keys, representatives)), start=1):
            if result is None:
                flat += 1
            else:
                first, second = result
                buckets[first].append(image_id)
                other_buckets[second].append(image_id)
            if count % 5000 == 0:
                print(f"Checked {count} original pixel arrays", flush=True)

    first_pairs = candidate_pairs(buckets)
    other_pairs = candidate_pairs(other_buckets)
    full_results = [{"first": a, "second": b, "canonical_grid": (a, b) in first_pairs,
                     "orderless_grid": (a, b) in other_pairs, "matches": full_matches(load(a), load(b))}
                    for a, b in sorted(first_pairs | other_pairs)]
    write_rows(out / "full_grid_pairs.private.jsonl", full_results)

    @lru_cache(maxsize=64)
    def cached_pixels(image_id):
        return load(image_id)

    selected = priority_pairs(lineage)
    overlap_results = []
    for (a, b), reasons in sorted(selected.items()):
        matches = []
        for orientation, oriented in orientations(cached_pixels(b)):
            if orientation == "identity":
                continue
            overlap = exact_overlap(cached_pixels(a), oriented)
            if overlap:
                matches.append({"orientation": orientation, "offset_y_x_area": overlap})
        overlap_results.append({"first": a, "second": b, "reasons": reasons, "matches": matches})
    write_rows(out / "priority_overlap.private.jsonl", overlap_results)
    print("Checked transformed source relationships and priority overlaps", flush=True)
    report = {
        "representatives_redecoded": len(representatives), "flat_representatives": flat,
        "full_grid_canonical_candidates": len(first_pairs),
        "full_grid_orderless_candidates": len(other_pairs),
        "full_grid_pairs_checked": len(full_results),
        "full_grid_matched_pairs": sum(bool(r["matches"]) for r in full_results),
        "priority_pairs_checked": len(selected),
        "priority_pairs_by_reason": dict(Counter(reason for reasons in selected.values() for reason in reasons)),
        "priority_pairs_with_overlap": sum(bool(r["matches"]) for r in overlap_results),
        "model_cache": validate_model_cache(model_view, groups, workers),
        **audited_coverage(groups, rows, lineage),
    }
    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2)
                                      + "\n", encoding="utf-8")
    if report["model_cache"]["pixel_mismatches"]:
        raise ValueError("Model view pixels differ from the audited candidate ledger")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "screening", "lineage", "model-view", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    review(args.audit, args.screening, args.lineage, args.model_view, args.out, args.workers)
