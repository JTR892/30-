"""Compare frozen development encoders across whole, target, and neighboring views."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import numpy as np
import torch

from weldstudy import augment, features, models
from weldstudy.xml_audit import sha256_file


VIEWS = ("whole", "roi", "context")
ARCHIVE_ATOL = 1e-4


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, result):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, ensure_ascii=False, indent=2)
        stream.write("\n")


def load_fields(manifest, arrays):
    """Read each selected array once. Preserve the original grayscale scale on crops."""
    fields = {}
    for ident, record in sorted(manifest["images"].items()):
        path = arrays / (ident + ".npy")
        if sha256_file(path) != record["array_sha256"]:
            raise ValueError("Selected array differs from the parent development image")
        pixels = np.load(path, allow_pickle=False)
        height, width = pixels.shape
        if pixels.dtype != np.uint16 or (height, width) != (record["height"], record["width"]):
            raise ValueError("Native pixels differ from scope")
        for view in VIEWS:
            rect = record[view]
            if rect is None:
                continue
            left, top, right, bottom = rect
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                raise ValueError("Region is outside native raster")
            if view == "whole" and rect != [0, 0, width, height]:
                raise ValueError("Whole field must retain all pixels")
            fields[(ident, view)] = pixels[top:bottom, left:right]
    return fields


def score_pairs(pages, vector_by_field):
    rows = {}
    for page in pages.values():
        pair = rows.setdefault(page["parent_page"], {
            "stratum": page["stratum"], "class_pair": page["class_pair"], "cosines": {},
        })
        a, b, view = page["A"], page["B"], page["view"]
        av, bv = (vector_by_field[(sample, view)].astype(np.float64) for sample in (a, b))
        if view in pair["cosines"]:
            raise ValueError("Repeated pair and view")
        pair["cosines"][view] = float(np.dot(av, bv))
    return rows


def summarize_group(rows):
    """Summarize one selection of complete pair rows, each weighted equally."""
    if not rows:
        return {"pairs": 0, **dict.fromkeys(VIEWS), "roi_minus_context": None}
    return {"pairs": len(rows),
            **{view: fmean(row["cosines"][view] for row in rows) for view in VIEWS},
            "roi_minus_context": fmean(row["cosines"]["roi"] - row["cosines"]["context"] for row in rows)}


def summarize_case(pair_rows):
    classes = {tuple(row["class_pair"]) for row in pair_rows.values()}
    complete = [row for row in pair_rows.values() if set(row["cosines"]) == set(VIEWS)]
    by_stratum = {s: summarize_group([row for row in complete if row["stratum"] == s]) for s in ("same", "apart")}
    gaps = {v: (by_stratum["same"][v] - by_stratum["apart"][v]
                if all(group["pairs"] for group in by_stratum.values()) else None) for v in VIEWS}
    groups = {"all": summarize_group(complete), **by_stratum}
    for combination in sorted(classes):
        subset = [row for row in complete if tuple(row["class_pair"]) == combination]
        name = " / ".join(combination)
        groups[name] = summarize_group(subset)
        for stratum in by_stratum:
            groups[f"{name} | {stratum}"] = summarize_group([row for row in subset if row["stratum"] == stratum])
    return {"complete_groups": groups, "same_minus_apart": gaps}


def pool_cases(cases):
    """Average within a configuration first, then weight configurations equally."""
    summaries = [c["complete_groups"] for c in cases]
    groups = {}
    for group in summaries[0]:
        cells = [s[group] for s in summaries]
        denominators = {c["pairs"] for c in cells}
        if len(denominators) != 1:
            raise ValueError("Configuration-specific pair denominators differ")
        n = denominators.pop()
        groups[group] = {
            "pairs_per_configuration": n, "configurations": len(cases),
            **{key: fmean(c[key] for c in cells) if n else None for key in (*VIEWS, "roi_minus_context")},
            "delta_signs": {name: sum(f(c["roi_minus_context"]) for c in cells) if n else 0
                            for name, f in (("positive", lambda x: x > 0), ("negative", lambda x: x < 0),
                                            ("zero", lambda x: x == 0))},
        }
    gaps = {v: (None if cases[0]["same_minus_apart"][v] is None else
                fmean(c["same_minus_apart"][v] for c in cases)) for v in VIEWS}
    return {"complete_groups": groups, "same_minus_apart": gaps}


def frozen_files(work, matrix, seed, size, arm):
    prefix = f"seed{seed}-n{size}/{arm}"
    names = (prefix + ".pt", prefix + "_clusters.npz")
    paths = [work / "run" / name for name in names]
    if any(sha256_file(path) != matrix["files"][name] for path, name in zip(paths, names)):
        raise ValueError("Terminal checkpoint or original vector archive differs from parent freeze")
    return paths


def encode_case(checkpoint_path, feature_path, keys, fields, condition):
    updates, size, seed, arm = condition
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    recipe = state["plan"]
    if (state["final_step"] != updates or recipe["updates"] != updates or recipe["cohort_size"] != size
            or recipe["initialization_seed"] != seed or recipe["image_size"] != [128, 192]
            or recipe["study_id"] != {128: "FC-P02", 512: "FC-P03"}[updates]):
        raise ValueError("Checkpoint differs from the specified terminal condition")
    pair = models.paired_models(attention_at=recipe["attention_at"], hidden_dim=recipe["hidden_dim"],
                                projection_dim=recipe["projection_dim"], initialization_seed=seed)
    model = dict(zip(("baseline", "spatial"), pair))[arm]
    model.load_state_dict(state["model"], strict=True)
    del pair, state
    transform = augment.RadiographViews(tuple(recipe["image_size"]), 0, 0)
    ordered = [fields[k] for k in keys]
    vectors = features.extract_features(model, ordered, transform, range(len(ordered)),
                                        batch_size=recipe["batch_size"], device=torch.device("cpu"))
    if vectors.shape != (len(keys), models.FEATURE_DIM):
        raise ValueError("Unexpected feature dimensions")
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1., atol=1e-6, rtol=0)
    whole_indexes = [i for i, (_, v) in enumerate(keys) if v == "whole"]
    with np.load(feature_path, allow_pickle=False) as archive:
        positions = {ident: i for i, ident in enumerate(archive["sample_ids"].tolist())}
        original = archive["features"][[positions[keys[i][0]] for i in whole_indexes]]
    error = float(np.abs(vectors[whole_indexes] - original).max())
    if not np.isfinite(error) or error > ARCHIVE_ATOL:
        raise ValueError(f"Full-image archive disagreement {error} exceeds {ARCHIVE_ATOL} for {condition}")
    return vectors, error


def run(plan_path, evidence, parent_blind, arrays, short_work, long_work, output):
    started = datetime.now(timezone.utc).isoformat()
    plan = read(plan_path)
    regions_path = evidence / "private/regions.json"
    packet_path = evidence / "private/packet_freeze.json"
    packet = read(packet_path)
    if (plan["study_id"] != "FC-P07" or packet["plan_sha256"] != sha256_file(plan_path)
            or packet["regions_sha256"] != sha256_file(regions_path)):
        raise ValueError("The region allocation and frozen protocol must agree")
    manifest = read(regions_path)
    parent = read(parent_blind / "private/packet_freeze.json")
    budgets = {}
    sources = {}
    for u, work in zip(plan["updates"], (short_work, long_work), strict=True):
        path = work / "run/outputs_frozen.json"
        digest = sha256_file(path)
        if digest != parent["inputs"][f"matrix_u{u}"]:
            raise ValueError("Development matrix differs from FC-P06 parents")
        budgets[u] = (work, read(path))
        sources[str(u)] = digest
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = load_fields(manifest, arrays)
    keys = list(fields)
    n_images = len(manifest["images"])
    if n_images != 29 or sum(v == "whole" for _, v in keys) != n_images:
        raise ValueError("Expected all 29 previously selected whole fields")
    torch.set_num_threads(4)
    with TemporaryDirectory(dir=output.parent) as temp:
        dest = Path(temp) / "models"
        features_dir = dest / "features"
        features_dir.mkdir(parents=True)
        details, cases = {}, []
        for updates, size, seed, arm in product(plan["updates"], plan["sizes"], plan["seeds"], plan["models"]):
            condition = (updates, size, seed, arm)
            name = f"u{updates}-n{size}-s{seed}-{arm}"
            checkpoint, archive = frozen_files(*budgets[updates], seed, size, arm)
            vectors, error = encode_case(checkpoint, archive, keys, fields, condition)
            np.savez(features_dir / (name + ".npz"), sample_ids=[k[0] for k in keys], views=[k[1] for k in keys],
                     features=vectors)
            pair_rows = score_pairs(manifest["pages"], dict(zip(keys, vectors)))
            details[name] = pair_rows
            cases.append({"case": name, "updates": updates, "size": size, "seed": seed, "arm": arm,
                          "max_whole_archive_error": error, **summarize_case(pair_rows)})
            print(f"{name}: {len(vectors)} vectors; full-field max error {error:.3g}", flush=True)
        summary = {"unique_images": n_images, "views_per_configuration": {v: sum(k[1] == v for k in keys) for v in VIEWS},
                   "archive_comparisons": n_images * len(cases), "max_whole_archive_error":
                   max(c["max_whole_archive_error"] for c in cases), "cases": cases, "combined": pool_cases(cases),
                   "by_arm": {arm: pool_cases([c for c in cases if c["arm"] == arm]) for arm in plan["models"]}}
        write(dest / "pair_cosines.json", details)
        write(dest / "summary.json", summary)
        write(dest / "freeze.json", {"study_id": plan["study_id"], "started_utc": started,
              "frozen_utc": datetime.now(timezone.utc).isoformat(), "plan_sha256": sha256_file(plan_path),
              "packet_freeze_sha256": sha256_file(packet_path), "regions_sha256": sha256_file(regions_path),
              "matrix_sha256": sources, "device": "cpu", "cpu_threads": torch.get_num_threads(), "torch": str(torch.__version__),
              "source_sha256": {str(p.name): sha256_file(p) for p in
                                  map(Path, (__file__, augment.__file__, features.__file__, models.__file__))},
              "files": {str(p.relative_to(dest)): sha256_file(p) for p in sorted(dest.rglob("*")) if p.is_file()}})
        dest.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("plan-path", "evidence", "parent-blind", "arrays", "short-work", "long-work", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
