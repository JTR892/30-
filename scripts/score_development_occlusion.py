"""Score registered original-canvas occlusions after feature and assignment freeze."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from weldstudy.xml_audit import sha256_file


VIEWS = ("whole", "global_target", "global_neighbor", "local_target", "local_neighbor")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def signs(values):
    return {"positive": int(np.count_nonzero(values > 0)),
            "zero": int(np.count_nonzero(values == 0)),
            "negative": int(np.count_nonzero(values < 0))}


def unit_vectors(values):
    vectors = np.asarray(values, dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("All feature vectors must have a finite positive norm")
    return vectors / norms


def drift_summary(target, neighbor):
    """Reduce C x N drifts within the image panel before averaging configurations."""
    delta = target - neighbor
    return {"images": target.shape[1], "configurations": target.shape[0],
            "target": float(target.mean(axis=1).mean()), "neighbor": float(neighbor.mean(axis=1).mean()),
            "target_minus_neighbor": float(delta.mean(axis=1).mean()),
            "configuration_signs": signs(delta.mean(axis=1)), "image_signs": signs(delta.mean(axis=0))}


def transitions(before, after):
    return {"pair_configurations": int(before.size),
            "intact_same": int(before.sum()), "intact_apart": int((~before).sum()),
            "masked_same": int(after.sum()), "masked_apart": int((~after).sum()),
            "same_to_apart": int(np.count_nonzero(before & ~after)),
            "apart_to_same": int(np.count_nonzero(~before & after))}


def score(vectors, clusters, cases, labels, pair_indices, strata, *, views=VIEWS, methods=("global", "local")):
    # Axis order is configuration, unique image, view, then representation dimension.
    z = unit_vectors(vectors)
    changed = 0.5 * np.square(z - z[:, :, :1, :]).sum(axis=-1)
    labels = np.asarray(labels)
    arms = np.asarray([case[3] for case in cases])
    case_primary = [dict(zip(("updates", "size", "seed", "arm"), case)) for case in cases]
    primary = {}
    for name, index in zip(methods, (1, 3), strict=True):
        target, neighbor = changed[:, :, index], changed[:, :, index + 1]
        primary[name] = {
            "all": drift_summary(target, neighbor),
            "by_arm": {arm: drift_summary(target[arms == arm], neighbor[arms == arm]) for arm in sorted(set(arms))},
            "by_reference": {label: drift_summary(target[:, labels == label], neighbor[:, labels == label])
                             for label in sorted(set(labels))},
        }
        for i, record in enumerate(case_primary):
            record[name] = {"target": float(target[i].mean()), "neighbor": float(neighbor[i].mean()),
                            "target_minus_neighbor": float((target[i] - neighbor[i]).mean())}

    left, right = np.asarray(pair_indices).T
    pair_cosines = np.einsum("cpvf,cpvf->cpv", z[:, left], z[:, right])
    coassigned = clusters[:, left] == clusters[:, right]
    original_same = coassigned[:, :, 0]
    strata = np.asarray(strata)
    intact_majority = np.sign(2 * original_same.sum(axis=0) - len(cases))
    if not np.array_equal(intact_majority, np.where(strata == "same", 1, -1)):
        raise ValueError("Intact cluster votes differ from original majority groups")
    gaps, centers = {}, {}
    for index, view in enumerate(views):
        per_stratum, switches, groups = {}, {}, {}
        votes = coassigned[:, :, index]
        majority = np.sign(2 * votes.sum(axis=0) - len(cases))
        for group in ("same", "apart"):
            keep = strata == group
            # Each model contributes one mean over the identical group of pairs.
            per_stratum[group] = float(pair_cosines[:, keep, index].mean(axis=1).mean())
            groups[group] = {"pairs": int(keep.sum()), **transitions(original_same[:, keep], votes[:, keep])}
            switches[group] = {"same": int(np.count_nonzero(majority[keep] == 1)),
                               "apart": int(np.count_nonzero(majority[keep] == -1)),
                               "tie": int(np.count_nonzero(majority[keep] == 0))}
        gaps[view] = {**per_stratum, "same_minus_apart": per_stratum["same"] - per_stratum["apart"]}
        centers[view] = {
            "image_configurations": int(clusters[:, :, 0].size),
            "image_assignment_changes": int(np.count_nonzero(clusters[:, :, 0] != clusters[:, :, index])),
            "pair_transitions": transitions(original_same, votes), "by_intact_majority": groups,
            "pair_majority_after_by_intact_majority": switches,
        }
    return {"primary": primary, "case_primary": case_primary, "gap": gaps, "fixed_center": centers}


def dose_summary(doses, sample_ids, *, views=VIEWS):
    out = {}
    for view in views[1:]:
        rows = [doses[ident][view] for ident in sample_ids]
        area = np.asarray([r["area_pixels"] for r in rows])
        modified = np.asarray([r["changed_pixels"] for r in rows])
        magnitudes = [r["normalized_mad"] for r in rows]
        out[view] = {"images": len(rows), "selected_pixels": int(area.sum()),
                     "changed_pixels": int(modified.sum()),
                     "mean_image_fraction_changed": float(np.mean(modified / area)),
                     "mean_normalized_mad": float(np.mean(magnitudes)),
                     "median_normalized_mad": float(np.median(magnitudes))}
    return out


def archive_rows(path, sample_ids, *, views=VIEWS):
    with np.load(path, allow_pickle=False) as archive:
        keys = list(zip(archive["sample_ids"].tolist(), archive["views"].tolist(), strict=True))
        positions = {key: i for i, key in enumerate(keys)}
        expected = list(product(sample_ids, views))
        if len(keys) != len(expected) or set(positions) != set(expected):
            raise ValueError("Frozen feature archive lacks the registered image-view grid")
        index = [positions[key] for key in expected]
        features = archive["features"][index].reshape(len(sample_ids), len(views), -1)
        clusters = archive["clusters"][index].reshape(len(sample_ids), len(views))
        if features.shape[-1] != 512 or clusters.dtype.kind not in "iu" or not ((clusters >= 0) & (clusters < 9)).all():
            raise ValueError("Expected 512 features and assignments to the original nine centers")
        return features, clusters


def frozen_scores(plan_path, models, parent_regions, parent_blind, *, views=VIEWS, methods=("global", "local")):
    plan, freeze = read(plan_path), read(models / "freeze.json")
    if freeze["study_id"] != plan["study_id"] or freeze["plan_sha256"] != sha256_file(plan_path):
        raise ValueError("Output freeze and registered plan differ")
    for name, digest in freeze["files"].items():
        if sha256_file(models / name) != digest:
            raise ValueError("Frozen inference output changed")
    packet_path = parent_regions / "private/packet_freeze.json"
    packet = read(packet_path)
    regions_path = parent_regions / "private/regions.json"
    key_path = parent_blind / "private/key.json"
    if (freeze["packet_sha256"] != sha256_file(packet_path)
            or freeze["regions_sha256"] != sha256_file(regions_path)
            or packet["regions_sha256"] != freeze["regions_sha256"]
            or packet["parent_hashes"]["key"] != sha256_file(key_path)):
        raise ValueError("Reference or region key differs from the frozen FC-P07 packet")
    if tuple(plan["views"]) != views:
        raise ValueError("Unsupported occlusion views")

    regions, original = read(regions_path), read(key_path)
    sample_ids = sorted(regions["images"])
    positions = {ident: i for i, ident in enumerate(sample_ids)}
    labels = {}
    for row in original["pages"].values():
        for side in ("A", "B"):
            image = row[side]
            if labels.setdefault(image["sample_id"], image["label"]) != image["label"]:
                raise ValueError("Conflicting reference class for reused image")
    pairs = [p for p in regions["pages"].values() if p["view"] == "whole"]
    if (len(sample_ids) != 29 or labels.keys() != positions.keys() or len(pairs) != 18
            or len({p["parent_page"] for p in pairs}) != len(pairs)):
        raise ValueError("Reference population differs from the fixed 29 images and 18 pairs")
    # Case records and feature/assignment arrays share this exact order.
    cases = list(product(plan["updates"], plan["sizes"], plan["seeds"], plan["models"]))
    vectors, clusters = [], []
    for updates, size, seed, arm in cases:
        name = f"features/u{updates}-n{size}-s{seed}-{arm}.npz"
        if name not in freeze["files"]:
            raise ValueError("Case not part of the inference freeze")
        z, y = archive_rows(models / name, sample_ids, views=views)
        vectors.append(z)
        clusters.append(y)
    if "dose.json" not in freeze["files"]:
        raise ValueError("Missing frozen perturbation doses")
    strata = [p["stratum"] for p in pairs]
    doses = read(models / "dose.json")
    if doses.keys() != positions.keys() or strata.count("same") != 9 or strata.count("apart") != 9:
        raise ValueError("Incomplete mapping to fixed dose or pair strata")
    stats = score(np.stack(vectors), np.stack(clusters), cases, [labels[s] for s in sample_ids],
                  [(positions[p["A"]], positions[p["B"]]) for p in pairs], strata, views=views, methods=methods)
    report = {"study_id": plan["study_id"], "unique_images": len(sample_ids), "pairs": len(pairs),
              "configurations": len(cases), "dose": dose_summary(doses, sample_ids, views=views), **stats}
    return report, doses


def run(plan_path, models, parent_regions, parent_blind, output):
    report, _ = frozen_scores(plan_path, models, parent_regions, parent_blind)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("plan-path", "models", "parent-regions", "parent-blind", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    run(**vars(parser.parse_args()))
