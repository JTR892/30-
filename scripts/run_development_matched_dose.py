"""Freeze original-canvas encoder responses at two paired native grayscale budgets."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from scripts import run_development_occlusion as occlusion
from scripts import run_development_region_encoders as encoders
from weldstudy import augment, features, models
from weldstudy.xml_audit import sha256_file


VIEWS = ("whole", "full_target", "full_neighbor", "half_target", "half_neighbor")
INT64_MAX = int(np.iinfo(np.int64).max)


def integer_total(values):
    """Exact sum of nonnegative integer values, using Python integers if needed."""
    if int(values.max(initial=0)) * values.size <= INT64_MAX:
        return int(values.sum(dtype=np.int64))
    return sum(map(int, values.flat))


def allocate(capacity, total, budget):
    """Integer proportional allocation. Equal remainders are resolved in native raster order."""
    if not 0 <= budget <= total:
        raise ValueError("Budget must lie within the native capacity")
    if budget == 0:
        return np.zeros_like(capacity)
    if budget == total:
        return capacity.copy()
    flat = capacity.ravel(order="C")
    if budget * int(flat.max()) <= INT64_MAX and total <= INT64_MAX:
        numerators = budget * flat
    else:
        numerators = budget * flat.astype(object)
    allocations = (numerators // total).astype(np.int64, copy=False)
    remainders = numerators % total
    extra = budget - integer_total(allocations)
    if extra:
        winners = np.argsort(-remainders, kind="stable")[:extra]
        allocations[winners] += 1
    return allocations.reshape(capacity.shape)


def paired_windows(pixels, target, neighbor):
    h, w = pixels.shape
    windows = []
    for left, top, right, bottom in (target, neighbor):
        if not (0 <= left < right <= w and 0 <= top < bottom <= h):
            raise ValueError("Selected rectangle exceeds the image")
        windows.append((slice(top, bottom), slice(left, right)))
    if (pixels[windows[0]].shape != pixels[windows[1]].shape or
            (max(target[0], neighbor[0]) < min(target[2], neighbor[2]) and
             max(target[1], neighbor[1]) < min(target[3], neighbor[3]))):
        raise ValueError("Matched rectangles must have equal dimensions and be disjoint")
    return windows


def make_views(pixels, target, neighbor, transform):
    if pixels.ndim != 2 or pixels.dtype != np.uint16:
        raise ValueError("Expected a native two-dimensional uint16 image")
    windows = paired_windows(pixels, target, neighbor)
    whole_canvas = transform.prepare(pixels).to(torch.float64)
    info = []
    for window in windows:
        original = pixels[window].astype(np.int64)
        median = int(np.rint(np.median(original)))
        difference = median - original
        capacity = np.abs(difference)
        info.append((original, median, difference, capacity, integer_total(capacity)))
    full_budget = min(row[-1] for row in info)
    views, doses = {"whole": pixels}, {}
    for site, window, row in zip(("target", "neighbor"), windows, info, strict=True):
        original, median, difference, capacity, total = row
        for level, budget in (("full", full_budget), ("half", full_budget // 2)):
            increments = allocate(capacity, total, budget)
            altered = pixels.copy()
            altered[window] = original + np.sign(difference) * increments
            actual = altered[window].astype(np.int64) - original
            measured = integer_total(np.abs(actual))
            changed = int(np.count_nonzero(actual))
            if (measured != budget or np.any(increments > capacity) or
                    int(np.count_nonzero(altered != pixels)) != changed):
                raise ValueError("Changes must meet the exact budget inside the selected rectangle")
            canvas_difference = transform.prepare(altered).to(torch.float64) - whole_canvas
            view = f"{level}_{site}"
            views[view] = altered
            doses[view] = {"area_pixels": original.size, "changed_pixels": changed, "fill_value": median,
                           "planned_l1": budget, "native_l1": measured, "capacity_l1": total,
                           "normalized_mad": measured / original.size / 65535,
                           "canvas_mean_abs": canvas_difference.abs().mean().item(),
                           "altered_native_sha256": sha256(altered.tobytes(order="C")).hexdigest()}
    return views, doses


def native_inputs(images, arrays):
    transform = augment.RadiographViews((128, 192), 0, 0)
    fields, doses = {}, {}
    for ident, record in sorted(images.items()):
        path = arrays / (ident + ".npy")
        if sha256_file(path) != record["array_sha256"]:
            raise ValueError("Array differs from the sealed development source")
        pixels = np.load(path, allow_pickle=False)
        if pixels.shape != (record["height"], record["width"]):
            raise ValueError("Native dimensions differ from the sealed source")
        views, doses[ident] = make_views(pixels, record["roi"], record["context"], transform)
        fields.update({(ident, view): views[view] for view in VIEWS})
    return fields, doses


def run(plan_path, parent_plan_path, parent, regions_dir, arrays, short_work, long_work, output):
    if output.exists():
        raise FileExistsError(output)
    plan = encoders.read(plan_path)
    previous_path = parent / "models/freeze.json"
    previous = encoders.read(previous_path)
    regions = regions_dir / "private/regions.json"
    packet = regions_dir / "private/packet_freeze.json"
    if (plan["study_id"] != "FC-P09" or tuple(plan["views"]) != VIEWS or plan["parent"] != previous["study_id"]
            or sha256_file(parent_plan_path) != previous["plan_sha256"]
            or sha256_file(regions) != previous["regions_sha256"] or sha256_file(packet) != previous["packet_sha256"]):
        raise ValueError("Plan, parent archive and geometry must match their freezes")
    started = datetime.now(timezone.utc).isoformat()
    budgets = {}
    for updates, work in zip(plan["updates"], (short_work, long_work), strict=True):
        matrix_path = work / "run/outputs_frozen.json"
        if sha256_file(matrix_path) != previous["matrix_sha256"][str(updates)]:
            raise ValueError("Training matrix changed since parent freeze")
        budgets[updates] = work, encoders.read(matrix_path)
    torch.set_num_threads(4)
    fields, doses = native_inputs(encoders.read(regions)["images"], arrays)
    if len(doses) != 29:
        raise ValueError("Registered paired development set requires 29 images")
    keys = list(fields)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        dest = Path(temp) / "models"
        (dest / "features").mkdir(parents=True)
        encoders.write(dest / "dose.json", doses)
        checks = []
        for updates, size, seed, arm in product(plan["updates"], plan["sizes"], plan["seeds"], plan["models"]):
            name = f"u{updates}-n{size}-s{seed}-{arm}"
            work, matrix = budgets[updates]
            checkpoint, archive = encoders.frozen_files(work, matrix, seed, size, arm)
            common_name = f"seed{seed}-n{size}/{arm}_common.npz"
            common = work / "run" / common_name
            relative = f"features/{name}.npz"
            intact = parent / "models" / relative
            if sha256_file(intact) != previous["files"][relative] or sha256_file(common) != matrix["files"][common_name]:
                raise ValueError("Frozen intact feature archive or common centers changed")
            vectors, archive_error = encoders.encode_case(checkpoint, archive, keys, fields, (updates, size, seed, arm))
            assignment, parent_error, count = occlusion.compare_and_assign(vectors, keys, intact, common)
            np.savez(dest / relative, sample_ids=[k[0] for k in keys], views=[k[1] for k in keys],
                     features=vectors, clusters=assignment)
            checks.append({"case": name, "original_max_error": archive_error, "p08_max_error": parent_error,
                           "intact_assignments_reproduced": count})
            print(f"{name}: {len(vectors)} frozen vectors; {count} intact assignments reproduced", flush=True)
        code_paths = [Path(m.__file__) for m in (occlusion, encoders, features, models, augment)] + [Path(__file__)]
        encoders.write(dest / "freeze.json", {
            "study_id": plan["study_id"], "started_utc": started, "frozen_utc": datetime.now(timezone.utc).isoformat(),
            "plan_sha256": sha256_file(plan_path), "parent_plan_sha256": sha256_file(parent_plan_path),
            "parent_models_sha256": sha256_file(previous_path), "regions_sha256": previous["regions_sha256"],
            "packet_sha256": previous["packet_sha256"], "matrix_sha256": previous["matrix_sha256"],
            "case_checks": checks, "device": "cpu", "cpu_threads": torch.get_num_threads(), "torch": str(torch.__version__),
            "source_sha256": {p.name: sha256_file(p) for p in code_paths},
            "files": {str(p.relative_to(dest)): sha256_file(p) for p in sorted(dest.rglob("*")) if p.is_file()}})
        dest.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("plan-path", "parent-plan-path", "parent", "regions-dir", "arrays", "short-work", "long-work", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
