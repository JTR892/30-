"""Build the six-endpoint evidence tables after the original RC-M01 replay passes."""
from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research_supplement.data.receipt import ROOT, check_file, read
from research_supplement.evaluation.export import ROLES, csv_bytes
from research_supplement.evaluation.replay import ARMS, RESULTS, SEEDS, SUP, require, rows
from research_supplement.verify import digest

TRAIN = "work/train/run"
SITE = "work/final/inference"
REGISTRATION = "abb66f006a304705cbc7a08cd4b42b19b781055e"
BEIJING = timezone(timedelta(hours=8))


def timeline(root):
    """Link the allocation, input seals, paired endpoints and scoring receipt."""
    events = []

    def event(name, path, field="frozen_utc"):
        record = read(root / path)
        stamp = datetime.fromisoformat(record[field])
        require(stamp.utcoffset() == timedelta(0), "Expected a UTC event: " + name)
        events.append(dict(event=name, utc=stamp.isoformat(timespec="microseconds"),
                           beijing=stamp.astimezone(BEIJING).isoformat(timespec="microseconds"),
                           file=path, field=field))
        return record

    seals = {role: event(role + "_input", f"work/{role}/input_seal.json") for role in ROLES}
    allocation = event("split_frozen", "evidence/allocation.json")
    split = event("split_verified", "evidence/split_verification.json", "verified_utc")
    access = event("train_access", "evidence/training_access.json", "checked_utc")
    matrix = event("train_started", f"{TRAIN}/outputs_frozen.json", "started_utc")
    require(split["registration_commit"] == REGISTRATION and split["all_intersections_zero"]
            and split["all_opaque_orders_replayed"] and split["final_references_opened"] is False,
            "Split registration or reference status differs")
    for rec in (split, access):
        check_file(root / "evidence/allocation.json", rec["allocation_sha256"])
    require(all(seals[r]["plan_sha256"] == allocation["plan_sha256"] for r in ROLES)
            and split["role_counts"] == allocation["role_counts"] ==
            {r: seals[r]["count"] for r in ROLES}, "Allocation and input seals disagree")
    for rec in (access, matrix["locked_inputs"]):
        require(rec["input_seal_sha256"] == allocation["input_seal_sha256"]["train"]
                and rec["plan_sha256"] == allocation["plan_sha256"], "Training input link differs")
    for seed in SEEDS:
        folder = f"seed{seed}-n4416"
        pair = folder + "/pair_frozen.json"
        check_file(root / TRAIN / pair, matrix["files"][pair])
        both = event(f"pair_{seed}", f"{TRAIN}/{pair}")
        require(both["locked_inputs"] == matrix["locked_inputs"] and
                all(matrix["files"][folder + "/" + f] == h for f, h in both["files"].items()),
                "Paired weights, features or inputs differ from matrix")
    event("training_frozen", f"{TRAIN}/outputs_frozen.json")
    review = event("training_verified", "evidence/training_verification.json", "checked_utc")
    handoff = event("final_handoff", "evidence/evaluation_handoff.json", "registered_utc")
    parent = handoff["parents"]["RC-M01"]
    require(parent["matrix_sha256"] == review["matrix_sha256"] and
            parent["frozen_utc"] == review["matrix_frozen_utc"] == matrix["frozen_utc"],
            "Training and final handoff disagree")
    infer = read(root / SITE / "input_seal.json")
    require(infer["source_seal_sha256"] == handoff["final_seal_sha256"] ==
            allocation["input_seal_sha256"]["final"] and
            all(infer[k] == seals["final"][k] for k in
                ("count", "manifest_sha256", "array_sha256", "frozen_utc")),
            "Evaluation view does not match the frozen final partition")
    event("final_started", f"{SITE}/run/outputs_frozen.json", "started_utc")
    predictions = event("predictions_frozen", f"{SITE}/run/outputs_frozen.json")
    score = event("reference_opened", "evidence/final_score/receipt.json", "reference_opened_utc")
    event("scored", "evidence/final_score/receipt.json", "scored_utc")
    require(score["predictions_frozen_utc"] == predictions["frozen_utc"], "Prediction time differs")
    require(all(a["utc"] < b["utc"] for a, b in zip(events, events[1:])), "Invalid event order")
    return events


def partitions(root):
    """Retain the original opaque order and distinguish record groups from physical sources."""
    split = rows(root / "configs/split.csv")
    components = {c["anchor"]: c for c in map(json.loads, (root / "configs/components.jsonl")
                                               .read_text(encoding="utf-8").splitlines())}
    counts = Counter(r["component"] for r in split)
    lineage, anchors = [], []
    for r in split:
        c = components[r["component"]]
        require(r["physical_weld"] == r["source_film"] == "unknown", "Undocumented physical ID")
        lineage.append(dict(sample_id=r["sample_id"], role=r["role"], order=r["order"],
                            component=r["component"], parent_role=c["role"],
                            graph_members=len(c["all_members"]), eligible_members=len(c["eligible_members"]),
                            selected_members=counts[r["component"]], physical_weld=r["physical_weld"],
                            source_film=r["source_film"]))
        if r["train_1104"] == "1":
            key = sha256(("RC-M01:train:" + r["sample_id"]).encode("utf-8")).hexdigest()
            anchors.append(dict(row=int(r["order"]), index=int(r["order"])-1, sample_id=r["sample_id"],
                                component=r["component"], rank_sha256=key))
    require(len(anchors) == 1104 and anchors == sorted(anchors, key=lambda r: (r["rank_sha256"], r["sample_id"]))
            and [a["row"] for a in anchors] == list(range(1, 1105)), "Incorrect anchor order")
    sections = [("common_1104", [r for r in split if r["train_1104"] == "1"])]
    sections.extend((role, [r for r in split if r["role"] == role]) for role in ROLES)
    sections.append(("formal_total", split))
    summary = []
    for name, items in sections:
        summary.append(dict(scope=name, contents=len(items), components=len({r["component"] for r in items}),
                            source_film_unknown=sum(r["source_film"] == "unknown" for r in items),
                            physical_weld_unknown=sum(r["physical_weld"] == "unknown" for r in items)))
    return anchors, lineage, summary


def array_summary(x):
    require(x.dtype.str == "<f4" and np.isfinite(x).all(), "Invalid frozen float matrix")
    norms = np.sqrt(np.square(x.astype(np.float64)).sum(axis=1))
    return dict(rows=len(x), cols=x.shape[1], dtype=x.dtype.str, nbytes=x.nbytes,
                l2_min=f"{norms.min():.9f}", l2_max=f"{norms.max():.9f}")


def array_hash(x):
    return sha256(x.tobytes(order="C")).hexdigest()


def models(root, anchors):
    """The caller has replayed every assignment and compared the ARIs to the paper."""
    scores = {(c["seed"], arm, c["fit"], c["metric"]): c[arm]
              for c in read(RESULTS)["cells"] if c["size"] == 4416 for arm in ARMS}
    weights = read(root / TRAIN / "outputs_frozen.json")["files"]
    ids = [r["sample_id"] for r in anchors]
    order_hash = sha256("".join(i + "\n" for i in ids).encode("utf-8")).hexdigest()
    features, centers, private, arrays, centroids = [], [], [], [], []
    for seed in SEEDS:
        folder = f"seed{seed}-n4416"
        for arm in ARMS:
            key = f"u276-n4416-s{seed}-{arm}"
            pt = f"{folder}/{arm}.pt"
            weight = weights[pt]
            has_weights = (root / "software/frozen-source.zip").is_file()
            if has_weights:
                check_file(root / TRAIN / pt, weight)
            paths = dict(train=f"{TRAIN}/{folder}/{arm}_clusters.npz",
                         common=f"{TRAIN}/{folder}/{arm}_common.npz",
                         centers=f"{SITE}/models/{key}.centers.npz", final=f"{SITE}/run/{key}.npz")
            private.append(dict(endpoint=key, weight_02=f"{TRAIN}/{pt}", weight_sha256=weight,
                                weight_check="file_and_record" if has_weights else "record_only",
                                anchor_order_sha256=order_hash, **paths,
                                **{k + "_sha256": digest(root / f) for k, f in paths.items()}))
            with np.load(root / paths["train"], allow_pickle=False) as train, \
                 np.load(root / paths["common"], allow_pickle=False) as common, \
                 np.load(root / paths["centers"], allow_pickle=False) as both, \
                 np.load(root / paths["final"], allow_pickle=False) as final:
                require(common["sample_ids"].tolist() == train["sample_ids"][:1104].tolist() == ids,
                        "Training or common-fit order differs: " + key)
                row = dict(endpoint=key, seed=seed, model=arm)
                for scope, data in [("train", train), ("final", final)]:
                    x = data["features"]
                    info = array_summary(x)
                    row.update({scope + "_" + k: v for k, v in info.items()})
                    arrays.append(dict(endpoint=key, file=paths[scope], field="features",
                                       **info, array_sha256=array_hash(x)))
                features.append(row)
                for fit, data in [("common", common), ("own", train)]:
                    x = both[fit]
                    require(array_hash(x) == array_hash(data["centers"]), "Center bytes differ")
                    info = array_summary(x)
                    arrays.append(dict(endpoint=key, file=paths["centers"], field=fit,
                                       **info, array_sha256=array_hash(x)))
                    fitted = np.bincount(data["assignments"], minlength=9)
                    assigned = np.bincount(final[fit], minlength=9)
                    centers.append(dict(endpoint=key, fit=fit, fit_rows=int(fitted.sum()), **info,
                                        occupied_final=int(np.count_nonzero(assigned)),
                                        final_sizes_desc=" ".join(map(str, sorted(assigned, reverse=True))),
                                        ari_all_2209=scores[seed, arm, fit, "ari"],
                                        ari_named_959=scores[seed, arm, fit, "defect_ari"]))
                    for j, center in enumerate(x):
                        centroids.append(dict(endpoint=key, fit=fit, center_index=j,
                                              fit_members=int(fitted[j]), final_members=int(assigned[j]),
                                              center_sha256=array_hash(center)))
    return features, centers, private, arrays, centroids


def tables(root):
    events = timeline(root)
    anchors, lineage, groups = partitions(root)
    features, centers, endpoints, arrays, centroids = models(root, anchors)
    public = {"evaluation/six_features.csv": features, "evaluation/six_centers.csv": centers,
              "configs/freeze_timeline.csv": events, "configs/lineage_summary.csv": groups}
    private = {"endpoints.csv": endpoints, "arrays.csv": arrays, "centroids.csv": centroids,
               "anchors_1104.csv": anchors, "record_lineage.csv": lineage}
    return public, private


def save(root):
    """Compare the public aggregates, then export only to a sibling of the private packet."""
    dest = root.with_name(root.name + "-review")
    require(not dest.resolve().is_relative_to(ROOT), "Keep review files outside Git")
    public, private = tables(root)
    for name, data in public.items():
        require(csv_bytes(data) == (SUP / name).read_bytes(), "Public evidence differs: " + name)
    files = {Path(k).name: csv_bytes(v) for k, v in {**public, **private}.items()}
    files["SHA256SUMS"] = "".join(sha256(b).hexdigest() + "  " + k + "\n"
                                   for k, b in sorted(files.items())).encode()
    if dest.exists():
        for name, data in files.items():
            require((dest / name).read_bytes() == data, "Review file changed: " + name)
    else:
        with TemporaryDirectory(dir=root.parent) as tmp:
            for name, data in files.items():
                (Path(tmp) / name).write_bytes(data)
            Path(tmp).rename(dest)
    print("6 endpoints, 12 feature matrices, 12 center sets, 1104 ordered anchors, 7361 record links")
    print("Split frozen:", public["configs/freeze_timeline.csv"][3]["beijing"])
    print("Weights:", private["endpoints.csv"][0]["weight_check"], "| Evidence:", dest)
