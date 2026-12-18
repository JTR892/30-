"""Read-only post-score analysis of archived RC-M01 and DEV-DEPTH outputs.

No image decoding, network execution, training, model selection or center fitting.
Only count tables, summary statistics and anonymous occupancies leave memory.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score

from scripts.boundary_analysis import (DOCS, ROOT, LABELS, ARMS, SIZES, FITS, SEEDS, METRICS, choose2, check,
                                       index, official, read, write)


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        for buf in iter(lambda: f.read(2**20), b""):
            h.update(buf)
    return h.hexdigest()


def sealed(path, expected):
    if digest(path) != expected:
        raise ValueError("Input differs from archived evidence")
    return path


def metadata(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pairs(*columns):
    return choose2(Counter(zip(*columns)).values())


def occupancy(y, k):
    return sorted(np.bincount(y, minlength=k).tolist(), reverse=True)


def partitions(a, b, k):
    """Compare equivalence relations. Optimize only the presentation of cluster names."""
    tab = np.bincount(a.astype(int)*k+b, minlength=k*k).reshape(k, k)
    rows, cols = linear_sum_assignment(tab, maximize=True)
    both = choose2(tab.ravel())
    return dict(min_unmatched=int(len(a)-tab[rows, cols].sum()),
                separate=choose2(tab.sum(axis=1))-both, unite=choose2(tab.sum(axis=0))-both,
                between_fits_ari=float(adjusted_rand_score(a, b)))


def transition(y, a, b, k):
    """Common fit to own fit. Each unordered pair changes status at most once."""
    t = partitions(a, b, k)
    joint = pairs(y, a, b)
    lost, gained = pairs(y, a)-joint, pairs(y, b)-joint
    changes = t["separate"]+t["unite"]
    if t["min_unmatched"] == 0 and changes:
        raise ValueError("Identical partitions cannot have discordant pairs")
    return dict(**t, same_split=lost, same_rejoined=gained, diff_repaired=t["separate"]-lost,
                diff_merged=t["unite"]-gained, changed_pairs=changes, changed_rate=changes/comb(len(y), 2))


def formal(work, evidence, ledger):
    from scripts.evaluate_receipt_main import verified_predictions, manifest_ids
    results = evidence / "final_score"
    proof = metadata(results / "receipt.json")
    raw = metadata(sealed(results / "aggregate.json", proof["aggregate_sha256"]))
    if raw != metadata(DOCS / "receipt_main_results_20261204.json"):
        raise ValueError("Public record differs from original score")
    src = work / "final/inference/run"
    manifest = metadata(sealed(src / "outputs_frozen.json", proof["prediction_freeze_sha256"]))
    if not manifest["frozen_utc"] < proof["reference_opened_utc"] <= proof["scored_utc"]:
        raise ValueError("Original archive does not precede reference scoring")
    ids, predictions, _ = verified_predictions(
        ROOT / "config/receipt_main.v1.json", work, evidence, evidence/"allocation.json")
    train = manifest_ids(work, "train")
    rows = index(official()["pairs.csv"], ("size", "seed", "model", "metric", "fit"))
    gaps = {}
    for size, seed, arm in product(SIZES, SEEDS, ARMS):
        with np.load(src / f"u276-n{size}-s{seed}-{arm}.npz", allow_pickle=False) as pred:
            x = pred["features"].astype(float)
        for fit, suffix in zip(FITS, ("common", "clusters")):
            p = work / f"train/run/seed{seed}-n{size}/{arm}_{suffix}.npz"
            with np.load(p, allow_pickle=False) as f:
                n = SIZES[0] if fit == "common" else size
                if f["sample_ids"].tolist() != train[:n]:
                    raise ValueError("Unexpected fit membership")
                d = cdist(x, f["centers"], "sqeuclidean")
            key = size, seed, arm, fit
            np.testing.assert_array_equal(np.argmin(d, axis=1), predictions[key])
            nearest = np.sort(d, axis=1)[:, :2]
            gaps[key] = nearest[:, 1]-nearest[:, 0]
    # Same reference and masks as the completed scoring. No new eligibility or selection.
    needed = set(ids)
    labels = {}
    with sealed(ledger, proof["reference_sha256"]).open(encoding="utf-8") as f:
        for r in map(json.loads, f):
            if r["sample_id"] in needed:
                if r["sample_id"] in labels:
                    raise ValueError("Duplicate final reference")
                labels[r["sample_id"]] = r["reference_label"]
    ref = np.array([labels[i] for i in ids])
    if Counter(ref) != raw["reference_counts"]["final"]:
        raise ValueError("Reference supports differ from the official score")
    occ, changes, overlaps = [], [], []
    for size, seed, arm, metric in product(SIZES, SEEDS, ARMS, METRICS):
        key = size, seed, arm, metric
        mask = ref != "无缺陷" if metric == "defect_ari" else np.ones(len(ids), bool)
        lab = ref[mask]
        meta = dict(size=size, seed=seed, model=arm, metric=metric, n=len(lab))
        for fit in FITS:
            k = size, seed, arm, fit
            y = predictions[k][mask]
            row = rows[key+(fit,)]
            if (pairs(lab), pairs(y), pairs(lab, y)) != (row["same"], row["kept"]+row["merged"], row["kept"]):
                raise ValueError("Archived assignments disagree with original published pairs")
            check(adjusted_rand_score(lab, y), row["ari"], k)
            sizes = occupancy(y, 9)
            occ.append(dict(**meta, fit=fit, nonempty=np.count_nonzero(sizes),
                            largest=sizes[0], largest_share=sizes[0]/len(y),
                            gap2_median=np.median(gaps[k][mask]),
                            **{f"n{i+1}": v for i, v in enumerate(sizes)}))
        a, b = (predictions[size, seed, arm, f][mask] for f in FITS)
        change = transition(lab, a, b, 9)
        # Release anonymous cross-tabulations, not cluster IDs or class names.
        # Use row and column ranks local to this comparison only.
        ranks = [np.argsort(np.argsort(-np.bincount(y, minlength=9), kind="stable")) for y in (a, b)]
        grid = 9*ranks[0][a]+ranks[1][b]
        common = np.bincount(grid, minlength=81)
        retained = Counter()
        for (cell, _), count in Counter(zip(grid, lab)).items():
            retained[cell] += comb(count, 2)
        overlaps.append(dict(**meta, counts=" ".join(map(str, common)),
                             same_pairs=" ".join(str(retained[cell]) for cell in range(81))))
        before, after = (rows[key+(f,)] for f in FITS)
        if (after["kept"]-before["kept"] != change["same_rejoined"]-change["same_split"] or
                after["merged"]-before["merged"] != change["diff_merged"]-change["diff_repaired"]):
            raise ValueError("Gross pair transitions disagree with net changes")
        if size == min(SIZES) and change["changed_pairs"]:
            raise ValueError("Smallest fit should be identical")
        changes.append(dict(**meta, **change))
    return {"occupancy.csv": occ, "transitions.csv": changes, "overlap.csv": overlaps}


def move(x, z, centers, original):
    """Signed projection onto every competitor normal, at the original fixed centers."""
    d = cdist(x, centers, "sqeuclidean")
    y = d.argmin(axis=1)
    np.testing.assert_array_equal(y, original)
    n = np.arange(len(x))
    # Distance to the closest separating hyperplane uses all rivals, not just the runner-up.
    lengths = cdist(centers, centers)[y]
    other = np.arange(len(centers))[None, :] != y[:, None]
    if np.any(lengths[other] == 0):
        raise ValueError("Coincident center locations")
    lengths[n, y] = 1
    margin = (d-d[n, y, None])/(2*lengths)
    margin[n, y] = np.inf
    radius = margin.min(axis=1)
    shift = z-x
    step = np.linalg.norm(shift, axis=1)
    along = shift@centers.T
    projected = (along-along[n, y, None])/lengths
    excess = (projected-margin).max(axis=1)
    if np.min(np.abs(excess)) < 1e-12:
        raise ValueError("Near-tie needs a separate endpoint check")
    endpoint = cdist(z, centers, "sqeuclidean").argmin(axis=1)
    np.testing.assert_array_equal(excess > 0, y != endpoint)
    long_enough = step >= radius
    if np.any((y != endpoint) & ~long_enough):
        raise ValueError("Boundary reached inside inscribed ball")
    hits = int(np.sum(y != endpoint))
    candidates = int(np.sum(long_enough))
    return dict(step_mean=float(step.mean()), radius_mean=float(radius.mean()),
                reach=candidates, reach_rate=candidates/len(y), crossed=hits, cross_rate=hits/len(y),
                short=len(y)-candidates, missed_direction=candidates-hits,
                changed_pairs=pairs(y)+pairs(endpoint)-2*pairs(y, endpoint))


def develop(folder):
    checks = folder/"precheck.json"
    locked = metadata(folder/"scoring_frozen.json")["inputs"]
    def get(meta, path):
        return meta[(Path("work") / folder.name / path.relative_to(folder)).as_posix()]
    manifests = metadata(sealed(checks, get(locked, checks)))["inputs"]
    plan = read(ROOT/"config/attention_seeds.20261213.csv")
    if [r["pair"] for r in plan] != list(map(str, range(1, 33))):
        raise ValueError("Incomplete development randomization schedule")
    cells = index(read(DOCS/"development_detail_depth_cells_20261214.csv"), ("scope", "fold", "pair", "arm"))
    output = []
    for scope, sizes in (("threefold", (51, 71, 70)), ("expanded", (1011,))):
        root = folder/"base"
        files = {}
        for stage in ("features", "fits", "predictions"):
            p = root/stage/scope/"frozen.json"
            files[stage] = metadata(sealed(p, get(manifests, p)))["files"]

        def archive(stage, name):
            return np.load(sealed(root/stage/scope/name, files[stage][name]), allow_pickle=False)

        for f, r in product(range(len(sizes)), plan):
            fold, seed = "fold"+str(f+1), r["initialization"]
            fn = f"{fold}-seed{seed}.npz"
            with archive("features", f"{fold}/query/seed{seed}.npz") as vec, \
                    archive("fits", fn) as fit, archive("predictions", fn) as pred:
                np.testing.assert_array_equal(vec["ids"], pred["ids"])
                np.testing.assert_array_equal(fit["train_ids"], pred["train_ids"])
                if set(vec["ids"]).intersection(fit["train_ids"]) or len(set(vec["ids"])) != sizes[f]:
                    raise ValueError("Invalid development query membership")
                v, centers, labels = {}, {}, {}
                for arm in ("B4p", "B4"):
                    v[arm], centers[arm], labels[arm] = vec[arm], fit["centers_"+arm], pred["pred_"+arm]
                    np.testing.assert_array_equal(centers[arm], pred["centers_"+arm])
                    np.testing.assert_allclose(np.linalg.norm(v[arm], axis=1), 1, atol=1e-10, rtol=0)
                    row = cells[scope, fold, r["pair"], arm]
                    count = np.sum([list(map(int, row[lab].split())) for lab in LABELS], axis=0)
                    np.testing.assert_array_equal(count, np.bincount(labels[arm], minlength=8))
                n = sizes[f]
                matched = partitions(labels["B4p"], labels["B4"], 8)
                changed = matched["separate"]+matched["unite"]
                for first, last in [("B4p", "B4"), ("B4", "B4p")]:
                    stats = move(v[first], v[last], centers[first], labels[first])
                    output.append(dict(scope=scope, fold=fold, pair=r["pair"], start=first, n=n, **stats,
                                       pair_rate=stats["changed_pairs"]/comb(n, 2),
                                       native_pair_changes=changed, native_pair_rate=changed/comb(n, 2)))
    return {"geometry.csv": output}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    sub = ap.add_subparsers(dest="analysis", required=True)
    formal_cli = sub.add_parser("formal")
    for option in ("work", "evidence", "ledger"):
        formal_cli.add_argument("--"+option, type=Path, required=True)
    sub.add_parser("development").add_argument("--archive", type=Path, required=True)
    args = ap.parse_args()
    rows = formal(args.work, args.evidence, args.ledger) if args.analysis == "formal" else develop(args.archive)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in rows.items():
        write(args.out/name, data)
        print(name, len(data))


if __name__ == "__main__":
    main()
