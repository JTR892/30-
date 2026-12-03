"""Prepare the registered whole, target and matched-neighbor development views."""
import argparse
from collections import Counter
from hashlib import sha256
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from scripts.prepare_development_blind_review import read, timestamp
from weldstudy.review_tasks import write_json
from weldstudy.xml_audit import sha256_file


def raster_box(box, width, height):
    """Convert a closed source interval to its contained pixel centers and half-open slices."""
    x0, y0, x1, y1 = box
    left, top = max(0, ceil(x0)), max(0, ceil(y0))
    right, bottom = min(width, floor(x1) + 1), min(height, floor(y1) + 1)
    if left < right and top < bottom:
        return [left, top, right, bottom]
    return None


def areas_overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def local_fields(raw_boxes, width, height):
    boxes = [r for box in raw_boxes if (r := raster_box(box, width, height)) is not None]
    if not boxes:
        return None, None
    def box_priority(box):
        left, top, right, bottom = box
        return -(right-left)*(bottom-top), top, left, bottom, right
    roi = min(boxes, key=box_priority)
    left, top, right, bottom = roi
    w, h = right - left, bottom - top
    # Python's stable sort preserves left, right, up, down for equal distances.
    for dx, dy in sorted([(-w, 0), (w, 0), (0, -h), (0, h)], key=lambda offset: abs(offset[0]) + abs(offset[1])):
        neighbor = [left + dx, top + dy, right + dx, bottom + dy]
        if (0 <= neighbor[0] and neighbor[2] <= width and 0 <= neighbor[1] and neighbor[3] <= height
                and not any(areas_overlap(neighbor, box) for box in boxes)):
            return roi, neighbor
    return roi, None


def page_map(parent_pages, images, seed, views):
    def order_key(entry):
        name, view = entry
        return sha256(f"{seed}:order:{name}:{view}".encode()).digest(), name, view
    entries = [(name, view) for name, page in parent_pages.items() for view in views
               if all(images[page[side]["sample_id"]][view] is not None for side in ("A", "B"))]
    pages = {}
    for i, (name, view) in enumerate(sorted(entries, key=order_key), 1):
        parent = parent_pages[name]
        sides = [parent[k]["sample_id"] for k in ("A", "B")]
        if sha256(f"{seed}:side:{name}:{view}".encode()).digest()[0] % 2:
            sides.reverse()
        pages[f"R{i:03d}"] = {"parent_page": name, "view": view, "class_pair": parent["class_pair"],
                               "stratum": parent["stratum"], "A": sides[0], "B": sides[1]}
    return pages


def display_plane(crop, window):
    lo, hi = window
    if hi == lo:
        return np.where(crop < lo, 0, np.where(crop > hi, 255, 128)).astype(np.uint8)
    return np.rint(255 * np.clip((crop.astype(np.float64) - lo) / (hi - lo), 0, 1)).astype(np.uint8)


def render_page(name, page, images, arrays, path):
    cell_w, cell_h, margin, header = 760, 470, 16, 45
    canvas = Image.new("L", (2*cell_w + 3*margin, 2*(cell_h+header) + 3*margin), 38)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=25)
    positions = {}
    for column, side in enumerate(("A", "B")):
        sample = page[side]
        left, top, right, bottom = images[sample][page["view"]]
        plane = display_plane(arrays[sample][top:bottom, left:right], images[sample]["window"])
        field = Image.fromarray(plane)
        # Fit the larger dimension exactly, matching ImageOps.contain rounding
        # while preserving at least one raster pixel for very thin reference boxes.
        scale = min(cell_w / field.width, cell_h / field.height)
        size = (max(1, round(field.width * scale)), max(1, round(field.height * scale)))
        normal = field.resize(size, Image.Resampling.LANCZOS)
        x0 = margin + column * (cell_w + margin)
        positions[side] = []
        for row, (polarity, image) in enumerate((("original", normal), ("inverted", ImageOps.invert(normal)))):
            y0 = margin + row * (cell_h + header + margin)
            draw.text((x0, y0 + 4), f"{name}   {side}   {polarity}", fill=245, font=font)
            x, y = x0 + (cell_w-image.width)//2, y0 + header + (cell_h-image.height)//2
            canvas.paste(image, (x, y))
            positions[side].append([x, y, image.width, image.height])
    canvas.save(path, format="PNG")
    return positions


def parent_inputs(evidence, parent_plan, plan):
    paths = {"key": evidence / "private/key.json", "results": evidence / "results.json",
             "freeze": evidence / "private/packet_freeze.json", "lock": evidence / "ratings_lock.json",
             "plan": parent_plan}
    hashes = {name: sha256_file(path) for name, path in paths.items()}
    key, results, packet, lock = (read(paths[k]) for k in ("key", "results", "freeze", "lock"))
    if (plan["parent"] != packet["study_id"] or plan["parent"] != key["study_id"]
            or results["pages"] != len(key["pages"]) or results["distinct_images"] != 29 or len(key["pages"]) != 18
            or key["packet_freeze_sha256"] != hashes["freeze"] or key["ratings_lock_sha256"] != hashes["lock"]
            or results["key_sha256"] != hashes["key"] or results["ratings_lock_sha256"] != hashes["lock"]
            or packet["plan_sha256"] != hashes["plan"] or lock["plan_sha256"] != hashes["plan"]
            or lock["packet_sha256"] != packet["page_sha256"]):
        raise ValueError("Parent input differs from the registered 18-pair FC-P06 evidence")
    return key["pages"], hashes


def prepare(plan_path, parent_plan, parent_evidence, arrays, out):
    plan = read(plan_path)
    parent_pages, parent_hashes = parent_inputs(parent_evidence, parent_plan, plan)
    selected = {}
    for page in parent_pages.values():
        for side in ("A", "B"):
            source = page[side]
            sample = source["sample_id"]
            record = {k: source[k] for k in ("array_sha256", "width", "height", "boxes")}
            if selected.setdefault(sample, record) != record:
                raise ValueError("Parent views disagree on a reused image")
    if len(selected) != 29:
        raise ValueError("Expected 29 original development images")
    images, pixels = {}, {}
    for sample, source in selected.items():
        path = arrays / (sample + ".npy")
        if sha256_file(path) != source["array_sha256"]:
            raise ValueError("Image data differ from sealed development input")
        data = np.load(path, allow_pickle=False)
        w, h = source["width"], source["height"]
        if data.dtype != np.uint16 or data.shape != (h, w):
            raise ValueError("Invalid native image dimensions or dtype")
        roi, context = local_fields(source["boxes"], w, h)
        images[sample] = {"array_sha256": source["array_sha256"], "width": w, "height": h,
                          "window": np.percentile(data, [1, 99]).tolist(), "raw_boxes": source["boxes"],
                          "whole": [0, 0, w, h], "roi": roi, "context": context}
        pixels[sample] = data
    pages = page_map(parent_pages, images, plan["sampling_seed"], plan["views"])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "private").exists() or (out / "blinded").exists():
        raise FileExistsError("A region packet already exists in the requested location")
    with TemporaryDirectory(dir=out) as staging:
        private, blinded = Path(staging) / "private", Path(staging) / "blinded"
        private.mkdir()
        blinded.mkdir()
        for name, page in pages.items():
            page["field_xywh"] = render_page(name, page, images, pixels, blinded / (name + ".png"))
        write_json(private / "regions.json", {"study_id": plan["study_id"], "images": images, "pages": pages})
        write_json(private / "packet_freeze.json", {
            "study_id": plan["study_id"], "plan_sha256": sha256_file(plan_path),
            "regions_sha256": sha256_file(private / "regions.json"), "parent_hashes": parent_hashes,
            "page_sha256": {p.name: sha256_file(p) for p in sorted(blinded.iterdir())},
            "source_sha256": sha256_file(Path(__file__)), "frozen_utc": timestamp()})
        blinded.rename(out / "blinded")
        private.rename(out / "private")
    print("Sealed pages by view:", dict(Counter(page["view"] for page in pages.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("plan-path", "parent-evidence", "arrays", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--parent-plan", type=Path, default=Path("config/development_blind_review.v1.json"))
    prepare(**vars(parser.parse_args()))
