"""Search prepartition audit records for shared stored image content."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from .review_tasks import write_json, write_jsonl


SUFFIX = re.compile(r"_(?:[01]_[01]|2_0)$")
HASH_RADIUS = 4
CORRELATION_THRESHOLD = 0.995


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def groups_in(graph, nodes):
    """Yield connected groups in the subgraph induced by the given nodes."""
    remaining = set(nodes)
    for first in sorted(remaining):
        if first not in remaining:
            continue
        remaining.remove(first)
        group = {first}
        waiting = [first]
        while waiting:
            for neighbor in graph.get(waiting.pop(), set()) & remaining:
                group.add(neighbor)
                remaining.remove(neighbor)
                waiting.append(neighbor)
        yield group


def closest_hash_pairs(hashes, shapes):
    """Count every pair in radius and retain each content's nearest candidate."""
    hashes = np.asarray(hashes, dtype=np.uint64)
    shapes = np.asarray(shapes, dtype=np.int64)
    byte_counts = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    nearest = {}
    counts = np.zeros(HASH_RADIUS + 1, dtype=np.int64)
    for index, value in enumerate(hashes):
        xored = hashes ^ value
        if hasattr(np, "bitwise_count"):
            distance = np.bitwise_count(xored)
        else:
            distance = byte_counts[xored.view(np.uint8).reshape(-1, 8)].sum(axis=1, dtype=np.uint8)
        distance[index] = HASH_RADIUS + 1
        in_radius = np.flatnonzero(distance <= HASH_RADIUS)
        counts += np.bincount(distance[in_radius], minlength=len(counts))
        if in_radius.size:
            tied = in_radius[distance[in_radius] == distance[in_radius].min()]
            shape_delta = np.abs(shapes[tied] - shapes[index]).sum(axis=1)
            nearest[index] = int(tied[shape_delta.argmin()])
    pairs = {tuple(sorted((index, other))) for index, other in nearest.items()}
    return (counts // 2).tolist(), nearest, pairs


def _overlap(a, b, dy, dx):
    """Return the area of an informative, identical rectangle at one offset."""
    ha, wa = a.shape
    hb, wb = b.shape
    top, left = max(0, dy), max(0, dx)
    bottom, right = min(ha, hb + dy), min(wa, wb + dx)
    if bottom <= top or right <= left:
        return 0
    area = (bottom - top) * (right - left)
    if area < 4096 or 2 * area < min(a.size, b.size):
        return 0
    first = a[top:bottom, left:right]
    second = b[top - dy:bottom - dy, left - dx:right - dx]
    if np.array_equal(first, second) and np.unique(first[::8, ::8]).size >= 32:
        return area
    return 0


def _candidate_offsets(a, b):
    """Use a 3×3 grid of local anchors to propose integer translations."""
    height, width = a.shape
    other_height, other_width = b.shape
    min_area = max(4096, (a.size + 1) // 2)
    min_height = (min_area + min(width, other_width) - 1) // min(width, other_width)
    min_width = (min_area + min(height, other_height) - 1) // min(height, other_height)
    span = min(3, height - 1, width - 1, other_height - 1, other_width - 1)
    tested = {(0, 0)}
    yield 0, 0
    for fy in (0.5, 0.25, 0.75):
        for fx in (0.5, 0.25, 0.75):
            y, x = int((height - 1 - span) * fy), int((width - 1 - span) * fx)
            corner = a[y, x]
            across = a[y, x + span]
            down = a[y + span, x]
            diagonal = a[y + span, x + span]
            if corner == across == down == diagonal:
                continue
            top = max(0, y - height + min_height)
            left = max(0, x - width + min_width)
            bottom = min(other_height - span, y + other_height - min_height + 1)
            right = min(other_width - span, x + other_width - min_width + 1)
            if bottom <= top or right <= left:
                continue
            ys, xs = np.where(b[top:bottom, left:right] == corner)
            ys, xs = ys + top, xs + left
            matches = (b[ys, xs + span] == across) & (b[ys + span, xs] == down)
            matches &= b[ys + span, xs + span] == diagonal
            for by, bx in zip(ys[matches].tolist(), xs[matches].tolist()):
                offset = y - by, x - bx
                if offset not in tested:
                    tested.add(offset)
                    yield offset


def exact_overlap(a, b):
    """Locate an informative exact overlap, with b's origin in a's coordinates."""
    if min(a.size, b.size) < 4096:
        return None
    if a.size > b.size:
        match = exact_overlap(b, a)
        return (-match[0], -match[1], match[2]) if match else None
    for dy, dx in _candidate_offsets(a, b):
        area = _overlap(a, b, dy, dx)
        if area:
            return dy, dx, area
    return None


def sampled_correlation(a, b):
    """Same-frame similarity for triage, using every eighth row and column."""
    if a.shape != b.shape:
        return None
    first, second = [image[::8, ::8].astype(np.float64) for image in (a, b)]
    first -= first.mean()
    second -= second.mean()
    length = np.sqrt(np.sum(first**2) * np.sum(second**2))
    if length:
        return float(np.clip(np.sum(first * second) / length, -1.0, 1.0))
    return None


def survey(audit, screening, out):
    audit, screening, out = [p.resolve() for p in (audit, screening, out)]
    root = Path(json.loads((audit / "summary.json").read_text())["dataset_root"]).resolve()
    if any(out == source or source in out.parents for source in (root, audit, screening)):
        raise ValueError("Write this survey to a new directory outside the input trees")
    out.mkdir(parents=True)
    rows = read_jsonl(audit / "images.jsonl")
    groups = sorted(read_jsonl(screening / "private_reference/content_groups.jsonl"),
                    key=lambda row: row["representative_image_id"])
    by_id = {row["image_id"]: row for row in rows}
    group_index = {member: i for i, group in enumerate(groups) for member in group["member_image_ids"]}
    if len(group_index) != len(rows) or group_index.keys() != by_id.keys():
        raise ValueError("Audit and screening member sets differ")
    reps = [by_id[group["representative_image_id"]] for group in groups]
    families = {"current_name": defaultdict(list), "historical_xml_path": defaultdict(list)}
    for row in rows:
        index = group_index[row["image_id"]]
        if groups[index]["pixel_sha256"] != row["pixel_sha256"] or groups[index]["dhash"] != row["dhash"]:
            raise ValueError("Audit and screening content keys differ")
        stem = Path(row["image_path"]).stem.casefold()
        families["current_name"][SUFFIX.sub("", stem)].append(index)
        historical = row["xml_source_path"].replace("\\", "/").casefold()
        if historical:
            families["historical_xml_path"][historical].append(index)

    candidates = defaultdict(set)
    family_counts = {}
    for channel, all_families in families.items():
        repeated = [members for members in all_families.values() if len(members) > 1]
        for members in repeated:
            for pair in combinations(sorted(set(members)), 2):
                candidates[pair].add(channel)
        family_counts[channel] = {
            "populated_files": sum(map(len, all_families.values())),
            "repeated_keys": len(repeated),
            "files_in_repeated_keys": sum(map(len, repeated)),
            "file_pairs_before_pixel_collapse": sum(len(m) * (len(m) - 1) // 2 for m in repeated),
            "distinct_content_pairs": sum(channel in channels for channels in candidates.values()),
        }

    hashes = [int(group["dhash"], 16) for group in groups]
    shapes = [(row["height"], row["width"]) for row in reps]
    radius_counts, nearest, perceptual_pairs = closest_hash_pairs(hashes, shapes)
    for pair in perceptual_pairs:
        candidates[pair].add("nearest_dhash")
    print(f"Examining {len(candidates)} distinct-content pairs", flush=True)

    @lru_cache(maxsize=96)
    def load(index):
        row = reps[index]
        with Image.open(root / row["image_path"]) as image:
            pixels = np.array(image)
        header = json.dumps([0, pixels.shape, pixels.dtype.str], separators=(",", ":")).encode()
        signature = hashlib.sha256(header)
        signature.update(pixels.tobytes(order="C"))
        if pixels.ndim != 2 or pixels.dtype != np.uint16 or signature.hexdigest() != row["pixel_sha256"]:
            raise ValueError("Decoded source differs from the audited single-channel uint16 array")
        return pixels

    def examine(pair):
        i, j = pair
        a, b = load(i), load(j)
        overlap = exact_overlap(a, b)
        correlation = sampled_correlation(a, b)
        return pair, overlap, correlation

    links, similar = [], []
    channel_success = Counter()
    ordered = sorted(candidates)
    with (out / "pair_evidence.jsonl").open("w", encoding="utf-8") as file:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for done, ((i, j), overlap, correlation) in enumerate(pool.map(examine, ordered), start=1):
                row = {"first_image_id": reps[i]["image_id"], "second_image_id": reps[j]["image_id"],
                       "channels": sorted(candidates[i, j]), "dhash_distance": (hashes[i] ^ hashes[j]).bit_count(),
                       "overlap_b_origin_y_x_area": overlap, "same_frame_correlation": correlation}
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                if overlap:
                    links.append((i, j))
                    channel_success.update(row["channels"])
                elif correlation is not None and correlation >= CORRELATION_THRESHOLD:
                    similar.append(row)
                if done % 5000 == 0:
                    print(f"Examined {done} pairs, {len(links)} exact overlaps", flush=True)

    parents = list(range(len(groups)))

    def find(index):
        while parents[index] != index:
            index = parents[index]
        return index

    for i, j in links:
        a, b = sorted((find(i), find(j)))
        parents[b] = a
    components = defaultdict(list)
    for index, group in enumerate(groups):
        components[find(index)].append(group)
    records = [
        {"content_component": f"content-{index:06d}", "source_group_status": "UNVERIFIED",
         "member_image_ids": sorted(member for group in members for member in group["member_image_ids"]),
         "distinct_contents": len(members), "candidate_contents": sum(g["eligible_candidate"] for g in members)}
        for index, members in enumerate(components.values())
    ]
    write_jsonl(out / "content_components.jsonl", records)
    write_jsonl(out / "similarity_queue.jsonl", similar)

    def pool_composition(pairs):
        composition = Counter(sum(groups[i]["eligible_candidate"] for i in pair) for pair in pairs)
        return {"both_held": composition[0], "mixed": composition[1], "both_candidates": composition[2]}

    source_pairs = {index for pair in candidates for index in pair}
    report = {
        "files": len(rows), "distinct_contents": len(groups), "family_search": family_counts,
        "tiff_metadata_presence": dict(Counter(tag for row in rows for tag in row["tiff_metadata"])),
        "historical_xml_paths_matching_current_basename": sum(
            Path(row["xml_source_path"].replace("\\", "/")).name.casefold() == Path(row["image_path"]).name.casefold()
            for row in rows if row["xml_source_path"]
        ),
        "dhash_distance_pair_counts": radius_counts, "dhash_radius_contents": len(nearest),
        "dhash_selected_pairs": len(perceptual_pairs), "examined_pairs": len(candidates),
        "examined_pair_composition": pool_composition(candidates),
        "contents_in_examined_pairs": len(source_pairs),
        "files_represented_in_examined_pairs": sum(groups[i]["member_count"] for i in source_pairs),
        "exact_distinct_content_links": len(links), "exact_links_by_channel": dict(channel_success),
        "exact_link_composition": pool_composition(links),
        "similarity_threshold": CORRELATION_THRESHOLD, "similarity_queue_pairs": len(similar),
        "pixel_duplicate_groups": sum(g["member_count"] > 1 for g in groups),
        "content_components": len(records),
        "components_containing_distinct_contents": sum(r["distinct_contents"] > 1 for r in records),
        "mixed_content_components": sum(0 < r["candidate_contents"] < r["distinct_contents"] for r in records),
        "candidate_contents_with_unverified_source": sum(g["eligible_candidate"] for g in groups),
    }
    write_json(out / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "screening", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(survey(args.audit, args.screening, args.out), indent=2))


if __name__ == "__main__":
    main()
