"""Check full-grid digital equivalence under strict gray-level remapping."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.check_receipt_pixel_relations import image_digest, orientations
from weldstudy.review_tasks import write_json, write_jsonl
from weldstudy.source_survey import read_jsonl


def occupied_counts(pixels):
    return np.bincount(pixels.ravel())


def histogram_key(pixels):
    """A necessary key for exact rank matches in either gray-level direction."""
    counts = occupied_counts(pixels)
    counts = counts[counts > 0].astype("<u8")
    if counts.size < 2:
        return None
    ordered_counts = min(counts.tobytes(), counts[::-1].tobytes())
    return (*sorted(pixels.shape), hashlib.sha256(ordered_counts).digest())


def dense_ranks(pixels):
    observed = np.flatnonzero(occupied_counts(pixels))
    lookup = np.empty(observed[-1] + 1, dtype=np.uint16)
    lookup[observed] = np.arange(observed.size, dtype=np.uint16)
    return lookup[pixels], observed.astype(np.int64)


def gray_map_type(first, second):
    if np.array_equal(first, second):
        return "unchanged"
    # int64 supports the products of two arbitrary uint16 differences.
    left = (first - first[0]) * (second[-1] - second[0])
    right = (second - second[0]) * (first[-1] - first[0])
    return "affine" if np.array_equal(left, right) else "nonlinear"


def full_gray_matches(first, second):
    left, a_levels = dense_ranks(first)
    right, b_levels = dense_ranks(second)
    if a_levels.size < 2 or a_levels.size != b_levels.size:
        return []
    highest = int(b_levels.size) - 1
    matches = []
    for orientation, aligned in orientations(right):
        if left.shape != aligned.shape:
            continue
        if np.array_equal(left, aligned):
            matches.append({"orientation": orientation, "order": "increasing",
                            "gray_map": gray_map_type(a_levels, b_levels)})
        if np.array_equal(left, highest - aligned):
            matches.append({"orientation": orientation, "order": "decreasing",
                            "gray_map": gray_map_type(a_levels, b_levels[::-1])})
    return matches


def review(audit, screening, out, workers):
    root = Path(json.loads((audit / "summary.json").read_text(encoding="utf-8"))["dataset_root"]).resolve()
    out = out.resolve()
    if any(out.is_relative_to(path.resolve()) for path in (root, audit, screening)):
        raise ValueError("Select a new output directory outside the input trees")
    out.mkdir(parents=True)
    rows = {row["image_id"]: row for row in read_jsonl(audit / "images.jsonl")}
    groups = read_jsonl(screening / "private_reference/content_groups.jsonl")
    members = [member for group in groups for member in group["member_image_ids"]]
    if len(members) != len(rows) or set(members) != rows.keys():
        raise ValueError("Audit and screening file membership differs")
    reps = {group["representative_image_id"]: group for group in groups}

    def load(image_id):
        row = rows[image_id]
        with Image.open(root / row["image_path"]) as image:
            pixels = np.array(image)
        if (pixels.ndim != 2 or pixels.dtype != np.uint16
                or image_digest(pixels) != row["pixel_sha256"]
                or row["pixel_sha256"] != reps[image_id]["pixel_sha256"]):
            raise ValueError("Decoded pixels differ from the audited uint16 image")
        return pixels

    def key_for(image_id):
        return histogram_key(load(image_id))

    buckets = defaultdict(list)
    constants = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for count, (image_id, key) in enumerate(zip(reps, executor.map(key_for, reps)), start=1):
            if key is None:
                constants += 1
            else:
                buckets[key].append(image_id)
            if count % 5000 == 0:
                print(f"Read {count} distinct pixel arrays", flush=True)

    pairs = []
    for members in buckets.values():
        for first, second in combinations(sorted(members), 2):
            matches = full_gray_matches(load(first), load(second))
            pairs.append({"first_image_id": first, "second_image_id": second, "matches": matches})
    result = {
        "representatives_redecoded": len(reps),
        "constant_representatives": constants,
        "histogram_candidate_pairs": len(pairs),
        "matched_pairs": sum(bool(pair["matches"]) for pair in pairs),
        "matches_by_map_type": Counter(f"{match['order']}_{match['gray_map']}"
                                       for pair in pairs for match in pair["matches"]),
    }
    write_jsonl(out / "gray_order_pairs.private.jsonl", pairs)
    write_json(out / "summary.json", result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "screening", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    review(args.audit, args.screening, args.out, args.workers)
