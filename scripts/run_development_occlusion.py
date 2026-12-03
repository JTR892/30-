"""Freeze full-canvas occlusion features and predictions under the original nine centers."""

import argparse
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from scripts import run_development_region_encoders as encoders
from weldstudy import augment, features, models
from weldstudy.xml_audit import sha256_file


VIEWS = ("whole", "global_target", "global_neighbor", "local_target", "local_neighbor")


def make_views(pixels, target, neighbor):
    """Derive every view from the intact native field; measure dose on the selected window."""
    if pixels.ndim != 2 or pixels.dtype != np.uint16:
        raise ValueError("Expected a two-dimensional native uint16 image")
    h, w = pixels.shape
    for l, t, r, b in (target, neighbor):
        if not (0 <= l < r <= w and 0 <= t < b <= h):
            raise ValueError("Occlusion rectangle outside the native field")
    l, t, r, b = target
    u, v, x, y = neighbor
    if (r-l, b-t) != (x-u, y-v) or (max(l,u) < min(r,x) and max(t,v) < min(b,y)):
        raise ValueError("Target and neighbor must have equal shape and be disjoint")
    global_fill = np.uint16(np.rint(np.median(pixels)))
    views, dose = {"whole": pixels}, {}
    for site, (left, top, right, bottom) in (("target", target), ("neighbor", neighbor)):
        window = pixels[top:bottom, left:right]
        local_fill = np.uint16(np.rint(np.median(window)))
        for method, value in (("global", global_fill), ("local", local_fill)):
            masked = pixels.copy()
            masked[top:bottom, left:right] = value
            changes = int(np.count_nonzero(window != value))
            if np.count_nonzero(masked != pixels) != changes:
                raise ValueError("Mask changed additional native pixels")
            name = f"{method}_{site}"
            views[name] = masked
            dose[name] = {"area_pixels": int(window.size), "changed_pixels": changes, "fill_value": int(value),
                          "normalized_mad": float(np.abs(window.astype(np.float64) - value).mean() / 65535)}
    return views, dose


def native_inputs(images, arrays):
    fields, dose = {}, {}
    for ident, record in sorted(images.items()):
        path = arrays / (ident + ".npy")
        if sha256_file(path) != record["array_sha256"]:
            raise ValueError("Selected development input differs from frozen pixels")
        pixels = np.load(path, allow_pickle=False)
        if pixels.shape != (record["height"], record["width"]):
            raise ValueError("Unexpected native dimensions")
        views, dose[ident] = make_views(pixels, record["roi"], record["context"])
        for view in VIEWS:
            fields[(ident, view)] = views[view]
    return fields, dose


def predict(vectors, centers):
    centers = np.asarray(centers, dtype=np.float64)
    vectors = np.asarray(vectors, dtype=np.float64)
    if (centers.shape != (9, vectors.shape[1]) or not np.isfinite(centers).all()
            or not np.isfinite(vectors).all()):
        raise ValueError("Fixed centers and vectors must be finite and aligned")
    return np.square(vectors[:, None, :] - centers[None, :, :]).sum(axis=2).argmin(axis=1)


def compare_and_assign(vectors, keys, previous, common):
    indices = [i for i, (_, v) in enumerate(keys) if v == "whole"]
    whole_ids = [keys[i][0] for i in indices]
    with np.load(previous, allow_pickle=False) as p7:
        position = {ident: i for i, (ident, view) in enumerate(zip(p7["sample_ids"], p7["views"]))
                    if view == "whole"}
        previous_vectors = p7["features"][[position[ident] for ident in whole_ids]]
    error = float(np.max(np.abs(vectors[indices] - previous_vectors)))
    if not np.isfinite(error) or error > encoders.ARCHIVE_ATOL:
        raise ValueError("Intact vectors differ from FC-P07 beyond registered tolerance")
    with np.load(common, allow_pickle=False) as archive:
        assign = predict(vectors, archive["centers"])
        index = {ident: i for i, ident in enumerate(archive["sample_ids"])}
        expected = archive["assignments"][[index[ident] for ident in whole_ids]]
    if not np.array_equal(expected, assign[indices]):
        raise ValueError("Intact predictions differ from archived common-fit assignments")
    return assign, error, len(indices)


def run(plan_path, parent_plan_path, parent, arrays, short_work, long_work, output):
    if output.exists():
        raise FileExistsError(output)
    plan = encoders.read(plan_path)
    if plan["study_id"] != "FC-P08" or tuple(plan["views"]) != VIEWS:
        raise ValueError("Unexpected occlusion protocol")
    started = datetime.now(timezone.utc).isoformat()
    packet = parent / "private/packet_freeze.json"
    regions = parent / "private/regions.json"
    model_freeze = parent / "models/freeze.json"
    stamp, previous = encoders.read(packet), encoders.read(model_freeze)
    inputs = {"parent_plan_sha256": sha256_file(parent_plan_path), "packet_sha256": sha256_file(packet),
              "regions_sha256": sha256_file(regions), "parent_models_sha256": sha256_file(model_freeze)}
    if (plan["parent"] != stamp["study_id"] or previous["study_id"] != stamp["study_id"]
            or previous["plan_sha256"] != inputs["parent_plan_sha256"] or stamp["plan_sha256"] != previous["plan_sha256"]
            or previous["packet_freeze_sha256"] != inputs["packet_sha256"]
            or stamp["regions_sha256"] != inputs["regions_sha256"] or previous["regions_sha256"] != stamp["regions_sha256"]):
        raise ValueError("Parent region and encoder evidence differ from FC-P07")
    budgets = {}
    for u, work in zip(plan["updates"], (short_work, long_work), strict=True):
        path = work / "run/outputs_frozen.json"
        if sha256_file(path) != previous["matrix_sha256"][str(u)]:
            raise ValueError("Training matrix changed since development region study")
        budgets[u] = work, encoders.read(path)
    fields, dose = native_inputs(encoders.read(regions)["images"], arrays)
    keys = list(fields)
    if len(dose) != 29 or len(keys) != len(dose) * len(VIEWS):
        raise ValueError("Missing paired fields in the registered image set")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "models"
        (dest / "features").mkdir(parents=True)
        encoders.write(dest / "dose.json", dose)
        checks = []
        for u, n, s, arm in product(plan["updates"], plan["sizes"], plan["seeds"], plan["models"]):
            name = f"u{u}-n{n}-s{s}-{arm}"
            work, matrix = budgets[u]
            checkpoint, archive = encoders.frozen_files(work, matrix, s, n, arm)
            common_name = f"seed{s}-n{n}/{arm}_common.npz"
            common = work / "run" / common_name
            feature_name = f"features/{name}.npz"
            old = parent / "models" / feature_name
            if (sha256_file(old) != previous["files"][feature_name]
                    or sha256_file(common) != matrix["files"][common_name]):
                raise ValueError("Previous features or common-center archive changed")
            vectors, archive_error = encoders.encode_case(checkpoint, archive, keys, fields, (u, n, s, arm))
            assignment, p7_error, count = compare_and_assign(vectors, keys, old, common)
            np.savez(dest / feature_name, sample_ids=[k[0] for k in keys], views=[k[1] for k in keys],
                     features=vectors, clusters=assignment)
            checks.append({"case": name, "original_max_error": archive_error,
                           "p07_max_error": p7_error, "intact_assignments_reproduced": count})
            print(f"{name}: {len(vectors)} frozen vectors; {count} intact assignments reproduced", flush=True)
        code = (Path(__file__), Path(encoders.__file__), Path(features.__file__), Path(models.__file__), Path(augment.__file__))
        encoders.write(dest / "freeze.json", {"study_id": plan["study_id"], "started_utc": started,
                       "frozen_utc": datetime.now(timezone.utc).isoformat(), "plan_sha256": sha256_file(plan_path),
                       **inputs, "matrix_sha256": previous["matrix_sha256"],
                       "case_checks": checks, "device": "cpu", "cpu_threads": torch.get_num_threads(), "torch": str(torch.__version__),
                       "source_sha256": {p.name: sha256_file(p) for p in code},
                       "files": {str(p.relative_to(dest)): sha256_file(p) for p in sorted(dest.rglob("*")) if p.is_file()}})
        dest.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("plan-path", "parent-plan-path", "parent", "arrays", "short-work", "long-work", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
