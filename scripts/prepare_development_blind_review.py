"""Build blinded development-pair pages and, after reading locks, attach source XML geometry."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations, product
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from weldstudy.review_tasks import write_json
from weldstudy.xml_audit import envelope_valid, parse_xml, sha256_file


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def token(seed, use, pair):
    return hashlib.sha256(f"{seed}:{use}:{pair[0]}:{pair[1]}".encode("utf-8")).digest()


def sample_pairs(ids, labels, assignments, classes, seed, quota):
    """Sort by whole-panel reuse across strata, before reading any review pixels."""
    if assignments.shape != (24, len(ids)) or len(ids) != len(set(ids)) or len(labels) != len(ids):
        raise ValueError("Expected 24 aligned common fits and unique development IDs")
    rows = {c: [i for i, label in enumerate(labels) if label == c] for c in classes}
    used = set()
    reuse = Counter()
    strata, counts = {}, {}
    for a, b in combinations(classes, 2):
        groups = {"same": [], "apart": []}
        count = Counter()
        for i, j in product(rows[a], rows[b]):
            pair = tuple(sorted((ids[i], ids[j])))
            votes = int(np.sum(assignments[:, i] == assignments[:, j]))
            group = "same" if votes > 12 else "apart" if votes < 12 else "tie"
            count[group] += 1
            if group != "tie":
                groups[group].append((pair, votes))
        counts[a, b] = {g: count[g] for g in ("same", "apart", "tie")}
        for group in ("same", "apart"):
            strata[a, b, group] = groups[group]
    picks = []
    for _ in range(quota):
        for (a, b, group), candidates in strata.items():
            remaining = ((p,v) for p,v in candidates if p not in used)
            def priority(item):
                p, _ = item
                return max(reuse[k] for k in p), sum(reuse[k] for k in p), token(seed, "select", p), p
            chosen = min(remaining, key=priority, default=None)
            if chosen is None:
                continue
            pair, votes = chosen
            used.add(pair)
            reuse.update(pair)
            picks.append((pair, a, b, group, votes))
    pages = {}
    for i,(pair, a, b, group, votes) in enumerate(sorted(picks, key=lambda x:(token(seed, "order", x[0]), x[0])), 1):
        left, right = pair if token(seed, "side", pair)[0] % 2 == 0 else pair[::-1]
        pages[f"P{i:02d}"] = {"class_pair": [a, b], "votes": votes, "stratum": group, "A": left, "B": right}
    return pages, [{"class_pair": list(pair), **value} for pair, value in counts.items()]


def render_page(page_id, samples, path):
    cell_w, cell_h, margin, header = 760, 470, 16, 45
    canvas = Image.new("L", (2*cell_w + 3*margin, 2*(cell_h+header) + 3*margin), 38)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=25)
    metadata = {}
    for column, (side, pixels) in enumerate(samples.items()):
        if pixels.ndim != 2 or pixels.dtype != np.uint16:
            raise ValueError("The registered development view requires 2D uint16 pixels")
        lo, hi = np.percentile(pixels, [1, 99])
        if hi > lo:
            plane = np.rint(255*np.clip((pixels.astype(np.float64)-lo)/(hi-lo), 0, 1)).astype(np.uint8)
        else:
            plane = np.where(pixels < lo, 0, np.where(pixels > hi, 255, 128)).astype(np.uint8)
        normal = ImageOps.contain(Image.fromarray(plane), (cell_w, cell_h), Image.Resampling.LANCZOS)
        x0 = margin+column*(cell_w+margin)
        positions = []
        for row, (polarity, copy) in enumerate((("original", normal), ("inverted", ImageOps.invert(normal)))):
            y0 = margin+row*(cell_h+header+margin)
            draw.text((x0, y0+4), f"{page_id}   {side}   {polarity}", fill=245, font=font)
            x = x0+(cell_w-copy.width)//2
            y = y0+header+(cell_h-copy.height)//2
            canvas.paste(copy, (x,y))
            positions.append([x, y, copy.width, copy.height])
        metadata[side] = {"window": [float(lo),float(hi)], "field_xywh": positions,
                          "width": pixels.shape[1], "height": pixels.shape[0]}
    canvas.save(path, format="PNG")
    return metadata


def prepare(plan_path, parent_plan, parent_analysis, short_work, long_work, development_evidence, out):
    from scripts.run_development_diagnostics import load_development
    plan, p5 = read(plan_path), read(parent_plan)
    proof = read(parent_analysis / "freeze.json")
    if proof["study_id"] != plan["parent"] or sha256_file(parent_plan) != proof["plan_sha256"]:
        raise ValueError("Parent analysis version differs from its freeze")
    ids, labels, matrix, _, inputs = load_development(p5, short_work, long_work, development_evidence)
    if inputs != proof["inputs"] or len(ids) != plan["panel_count"]:
        raise ValueError("Selected development inputs differ from FC-P05")
    v = plan["votes"]
    votes = np.stack([matrix[u,n,s,m,v["fit"]] for u,n,s,m in product(v["updates"],v["sizes"],v["seeds"],v["models"])])
    mapping, counts = sample_pairs(ids, labels, votes, plan["classes"], plan["sampling_seed"], plan["pairs_per_stratum"])
    by_id = dict(zip(ids, labels))
    seal = read(short_work/"input_seal.json")
    if (out/"private").exists() or (out/"blinded").exists():
        raise FileExistsError("A blind package already exists at the selected destination")
    out.mkdir(parents=True, exist_ok=True)
    refs_path = development_evidence/"prepared/references.private.jsonl"
    used = {row[k] for row in mapping.values() for k in ("A","B")}
    with refs_path.open(encoding="utf-8") as stream:
        members = {r["sample_id"]:r["member_image_ids"] for r in map(json.loads, stream) if r["sample_id"] in used}
    with TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp); blinded, private = folder/"blinded", folder/"private"
        blinded.mkdir(); private.mkdir()
        pages = {}
        for name, row in mapping.items():
            samples, side_data = {}, {}
            for k in ("A","B"):
                sid = row[k]
                file = short_work/"view/arrays"/(sid+".npy")
                digest = sha256_file(file)
                if digest != seal["array_sha256"][sid] or not members[sid]:
                    raise ValueError("Selected content lacks matching development input evidence")
                samples[k] = np.load(file, allow_pickle=False)
                side_data[k] = {"sample_id":sid, "label":by_id[sid], "member_image_ids":members[sid],
                                "array_sha256":digest}
            metadata = render_page(name, samples, blinded/(name+".png"))
            pages[name] = {**row, **{k:{**side_data[k], **metadata[k]} for k in ("A","B")}}
        key = private/"selection.json"
        write_json(key, {"study_id":plan["study_id"], "pages":pages, "candidate_counts":counts})
        hashes = {p.name:sha256_file(p) for p in sorted(blinded.glob("*.png"))}
        write_json(private/"packet_freeze.json", {"study_id":plan["study_id"], "plan_sha256":sha256_file(plan_path),
                   "parent_freeze_sha256":sha256_file(parent_analysis/"freeze.json"), "inputs":inputs,
                   "source_sha256":sha256_file(Path(__file__)), "selection_sha256":sha256_file(key),
                   "page_sha256":hashes, "frozen_utc":timestamp()})
        private.rename(out/"private")
        blinded.rename(out/"blinded")
    print(f"Sealed {len(mapping)} neutral two-sided pages.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("plan-path","parent-plan","parent-analysis","short-work","long-work","development-evidence","out"):
        parser.add_argument("--"+flag, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
