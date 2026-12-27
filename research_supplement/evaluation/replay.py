"""Offline replay of archived RC-M01 arrays. No training, center fitting or inference."""
import argparse
import csv
from collections import Counter
from itertools import combinations, product
import json
from math import comb
from pathlib import Path
from statistics import mean
from zipfile import ZipFile
from hashlib import sha256

import numpy as np

from research_supplement.data.receipt import ROOT, read, check_file
from research_supplement.evaluation.export import CONFIG, ROLES, csv_bytes
from scripts.boundary_analysis import HOME, official
from scripts.verify_boundary import joint_tables

SUP = ROOT / "research_supplement"
RESULTS = ROOT / "docs/receipt_main_results_20261204.json"
COUNTS = ROOT / "docs/receipt_main_pair_totals_20261204.json"
ARMS = ("baseline", "spatial")
SEEDS = (17, 42, 101)
GOOD = "无缺陷"


def require(test, message):
    if not test:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def checksum_folder(folder):
    for row in (folder/"SHA256SUMS").read_text().splitlines():
        digest, name = row.split("  ", 1)
        path = (folder/name).resolve()
        require(path.is_relative_to(folder), "Invalid archive path")
        check_file(path, digest)


def split_replay(root):
    """Recover group membership and the registered order independently of the split CSV."""
    cfg, ev, work = root/"configs", root/"evidence", root/"work"
    allocation = read(ev/"allocation.json")
    check_file(CONFIG, allocation["plan_sha256"])
    check_file(cfg/"receipt_main.v1.json", allocation["plan_sha256"])
    check_file(cfg/"components.jsonl", allocation["parent_component_ledger_sha256"])
    eligible, owner, reserve, old = [], {}, {}, set()
    for c in map(json.loads, (cfg/"components.jsonl").read_text().splitlines()):
        members, chosen, anchor = c["all_members"], c["eligible_members"], c["anchor"]
        require(anchor == min(members) and len(set(members)) == len(members)
                and not any(x in owner for x in members) and set(chosen) <= set(members)
                and len(set(chosen)) == len(chosen), "Invalid component")
        owner.update(dict.fromkeys(members, anchor))
        if c["role"] == "reserve":
            reserve[anchor] = chosen
        elif c["role"] == "development_linked":
            eligible.extend(chosen)
        elif c["role"] == "holdout":
            old.update(chosen)
    require((len(owner), len(set(owner.values())), len(eligible), len(old)) == (32676,3552,22163,2049),
            "Unexpected parent ledger")
    def order(items, tag):
        return sorted(items, key=lambda x: (sha256(f"RC-M01:{tag}:{x}".encode()).digest(), x))
    ids = {"train": order(eligible, "train")[:4416], "calibration": [], "final": []}
    for anchor in order(reserve, "calibration"):
        ids["calibration" if len(ids["calibration"]) < 736 else "final"].extend(reserve[anchor])
    ids["calibration"].sort()
    ids["final"].sort()
    require([len(ids[r]) for r in ROLES] == [4416,736,2209], "Incorrect partition sizes")
    def samples(path):
        return [r["sample_id"] for r in rows(path)]
    require(samples(cfg/"old-holdout.csv") == sorted(old), "Old holdout differs")
    rec = read(cfg/"registration.json")["inputs_sha256"]
    history = set()
    for h in ("pilot","scale"):
        path = cfg/f"history-{h}.csv"
        check_file(path, rec[h+"_manifest"])
        history.update(samples(path))
    require(len(history)==2560 and history <= set(eligible) and len(history.intersection(ids["train"]))==487,
            "History differs")
    groups = [{owner[x] for x in seq} for seq in (*ids.values(), old)]
    require(list(map(len,groups)) == [327,328,980,938] and
            all(a.isdisjoint(b) for a,b in combinations(groups,2)), "Recorded groups overlap or differ")
    split = rows(cfg/"split.csv")
    require(len(split) == 7361, "Split row count")
    for role in ROLES:
        seal = work/role/"input_seal.json"
        path = work/role/"view/samples.csv"
        check_file(seal, allocation["input_seal_sha256"][role])
        check_file(path, read(seal)["manifest_sha256"])
        require(samples(path) == ids[role] and set(ids[role]) == set(read(seal)["array_sha256"]),
                "Split does not match input seals")
        detail = [r for r in split if r["role"] == role]
        require([r["sample_id"] for r in detail] == ids[role], "Unexpected split order")
        for i,r in enumerate(detail, 1):
            require(r["component"] == owner[r["sample_id"]] and int(r["order"]) == i and
                    r["source_film"] == r["physical_weld"] == "unknown" and
                    all(int(r[f"train_{n}"]) == (role=="train" and i<=n) for n in (1104,2208,4416)),
                    "Invalid nested split or provenance")
    return ids


def nearest(x, centers, recorded):
    require(centers.shape == (9,512) and np.isfinite(centers).all(), "Invalid centers")
    v = x.astype(np.float64)
    distances = np.column_stack([np.square(v-c).sum(axis=1) for c in centers])
    estimated = distances.argmin(axis=1)
    np.testing.assert_array_equal(recorded, estimated)
    first, second = np.partition(distances, 1, axis=1)[:, :2].T
    return estimated, second-first


def vectors(data, ids):
    require(data["sample_ids"].tolist() == ids, "Wrong feature order")
    x = data["features"]
    require(x.shape == (len(ids),512) and x.dtype == np.float32, "Feature layout differs")
    np.testing.assert_allclose(np.linalg.norm(x,axis=1), 1, atol=1e-6, rtol=0)
    return x


def endpoints(root, ids, sizes):
    run = root/"work/train/run"
    site = root/"work/final/inference"
    ev = root/"evidence"
    score = read(ev/"final_score/receipt.json")
    check_file(ev/"final_score/aggregate.json",score["aggregate_sha256"])
    require(read(ev/"final_score/aggregate.json")==read(RESULTS), "Official aggregate differs")
    frozen = run/"outputs_frozen.json"
    check_file(frozen,read(ev/"training_verification.json")["matrix_sha256"])
    check_file(site/"run/outputs_frozen.json",score["prediction_freeze_sha256"])
    m, f = read(frozen), read(site/"run/outputs_frozen.json")
    check_file(site/"models/bundle.json", f["locked_inputs"]["bundle_sha256"])
    for file, field in [("evaluation_recipe.json", "plan_sha256"), ("input_seal.json", "input_seal_sha256")]:
        check_file(site/file, f["locked_inputs"][field])
    check_file(ev/"evaluation_handoff.json", f["locked_inputs"]["registration_sha256"])
    check_file(ev/"final_inference_access.json", f["locked_inputs"]["access_sha256"])
    check_file(ev/"allocation.json", read(ev/"evaluation_handoff.json")["allocation_sha256"])
    check_file(ev/"split_verification.json", read(ev/"training_access.json")["split_verification_sha256"])
    bundle = read(site/"models/bundle.json")
    check_file(frozen,bundle["parents"]["RC-M01"]["matrix_sha256"])
    require(m["frozen_utc"] < f["started_utc"] < f["frozen_utc"] < score["reference_opened_utc"]
            <=score["scored_utc"], "Freeze order differs")
    check_file(CONFIG,m["locked_inputs"]["plan_sha256"])
    check_file(CONFIG,f["locked_inputs"]["original_plan_sha256"])
    require(len(f["files"])==18 and score["assignment_records_checked"]==79524, "Incomplete freeze")
    require(score["reference_sha256"] == read(ev/"allocation.json")["reference_ledger_sha256"],
            "Reference version differs")
    def locked(rel):
        path = run/rel
        check_file(path,m["files"][str(rel)])
        return path
    if len(sizes)==3:
        for rel in m["files"]:
            locked(rel)
        program = read(ev/"training_access.json")
        with ZipFile(root/"software/frozen-source.zip") as z:
            files = {f"src/weldstudy/{k}.py": h for k,h in program["software_sha256"].items()}
            files.update({"scripts/run_receipt_main_training.py":program["launcher_sha256"],
                          "requirements-training-macos-arm64.lock.txt":program["package_lock_sha256"],
                          "src/weldstudy/receipt_holdout.py":f["locked_inputs"]["runner_sha256"],
                          "scripts/evaluate_receipt_main.py":f["locked_inputs"]["launcher_sha256"]})
            for file,h in files.items():
                require(sha256(z.read(file)).hexdigest()==h, f"Code mismatch: {file}")
    predictions, gaps, summary, history = {}, {}, [], [{} for _ in range(276)]
    for size,seed in product(sizes,SEEDS):
        group = Path(f"seed{seed}-n{size}")
        trace = read(locked(group/"pair_summary.json"))
        require(len(trace["same_batch_digests"])==276, "Paired batch count differs")
        for arm in ARMS:
            key = f"u276-n{size}-s{seed}-{arm}"
            require(bundle["files"][key+".pt"]==m["files"][str(group/(arm+".pt"))], "Weight mismatch")
            final = site/"run"/(key+".npz")
            check_file(final,f["files"][final.name])
            receipt = read(site/"run/receipts"/(key+".json"))
            require(receipt["prediction_sha256"] == f["files"][final.name] and
                    receipt["locked_inputs"] == f["locked_inputs"] and
                    receipt["evaluation_input_sha256"] == f["evaluation_input_sha256"],
                    "Prediction receipt differs from frozen matrix")
            cf = site/"models"/(key+".centers.npz")
            check_file(cf,bundle["files"][cf.name])
            with np.load(final,allow_pickle=False) as test, np.load(cf,allow_pickle=False) as both, \
                 np.load(locked(group/(arm+"_clusters.npz")),allow_pickle=False) as training, \
                 np.load(locked(group/(arm+"_common.npz")),allow_pickle=False) as common:
                train = vectors(training, ids["train"][:size])
                x = vectors(test,ids["final"])
                require(common["sample_ids"].tolist()==ids["train"][:1104], "Common prefix differs")
                for fit, data, n in (("common",common,1104), ("own",training,size)):
                    centers = both[fit]
                    np.testing.assert_array_equal(data["centers"],centers)
                    nearest(train[:n],centers,data["assignments"])
                    k = size,seed,arm,fit
                    predictions[k], gaps[k] = nearest(x,centers,test[fit])
                if size==1104:
                    np.testing.assert_array_equal(both["common"],both["own"])
            h = trace["runs"][arm]
            loss = h["losses"]
            require(len(loss)==h["updates"]==276 and np.isfinite(loss).all() and
                    h["per_image_exposures"]==[4416//size]*size and h["finite_gradients_last_step"],
                    "Invalid optimizer history")
            summary.append(dict(size=size,seed=seed,model=arm,steps=h["updates"],
                                exposures=h["image_exposures"],train_rows=size,final_rows=len(x),
                                feature_columns=512,feature_bytes=train.nbytes+x.nbytes,
                                center_sets=2,k=9,first_loss=loss[0],last_loss=loss[-1]))
            for i, value in enumerate(loss,1):
                history[i-1].update({"update":i, key:value})
    return predictions, gaps, summary, history


def check_fit_changes(predictions, gaps, ref):
    """Reconstruct Fig. 4 inputs from paired predictions, including within-cell same-class pairs."""
    def key(r):
        return int(r["size"]),int(r["seed"]),r["model"],r["metric"]
    overlap = {key(r):r for r in rows(HOME/"overlap.csv")}
    occupancy = {(*key(r),r["fit"]):r for r in rows(HOME/"occupancy.csv")}
    checked = 0
    for size, seed, arm in sorted({k[:3] for k in predictions}):
        for metric, mask in (("ari",np.ones(len(ref),bool)),("defect_ari",ref!=GOOD)):
            record = (size,seed,arm,metric)
            ranks = []
            for fit in ("common","own"):
                k = (size,seed,arm,fit)
                y = predictions[k][mask]
                sizes = np.bincount(y,minlength=9)
                order = np.argsort(-sizes,kind="stable")
                ranks.append(np.argsort(order)[y])
                occ = occupancy[(*record,fit)]
                require(sizes[order].tolist()==[int(occ[f"n{i}"]) for i in range(1,10)],"Occupancy differs")
                require(abs(np.median(gaps[k][mask])-float(occ["gap2_median"]))<1e-12,"Center gap differs")
            cells = 9*ranks[0]+ranks[1]
            retained = [0]*81
            for (cell,_), count in Counter(zip(cells,ref[mask])).items():
                retained[cell] += comb(count,2)
            actual = overlap[record]
            require(np.bincount(cells,minlength=81).tolist()==list(map(int,actual["counts"].split()))
                    and retained==list(map(int,actual["same_pairs"].split())),"Paired fit cross-table differs")
            checked += 1
    joint_tables(HOME,official())
    print(checked,"cross-tables and",2*checked,"occupancy / center-gap rows reconstructed from vectors")


def score(root, ids, predictions, gaps):
    # Only reached after both nearest-center assignments agree for every requested endpoint.
    table = rows(root/"scoring/references.csv")
    labels = {r["sample_id"]: r["reference_label"] for r in table}
    require(len(labels)==len(table)==7361, "Invalid reference table")
    rc = read(RESULTS)
    for role,counts in rc["reference_counts"].items():
        selected = ids["train"][:int(role[6:])] if role.startswith("train_") else ids[role]
        require(Counter(labels[i] for i in selected)==counts,"Support differs")
    ref = np.array([labels[i] for i in ids["final"]])
    check_fit_changes(predictions, gaps, ref)
    classes = list(rc["reference_counts"]["final"])
    published = {(r["size"],r["seed"],r["model"],r["fit"],r["metric"]):r for r in read(COUNTS)["rows"]}
    scores, hist = {}, []
    def pairs(values):
        return sum(comb(n,2) for n in Counter(values).values())
    for (size,seed,arm,fit),y in predictions.items():
        for rank,c in enumerate(np.argsort(-np.bincount(y,minlength=9),kind="stable"),1):
            by_class = Counter(ref[y==c])
            hist.append(dict(size=size,seed=seed,model=arm,fit=fit,rank=rank,
                             **{name:by_class[name] for name in classes}))
        for metric,mask in (("ari",np.ones(len(y),bool)),("defect_ari",ref!=GOOD)):
            a,b = ref[mask],y[mask]
            t,r,q,h = comb(len(a),2),pairs(a),pairs(b),pairs(zip(a,b))
            k = size,seed,arm,fit,metric
            row = published[k]
            require([t,r,q,h]==[row[n] for n in ("total_pairs","reference_pairs","cluster_pairs","joint_pairs")],
                    f"Integer mismatch at {k}")
            scores[k] = 2*(t*h-r*q)/(t*(r+q)-2*r*q)
    for row in rc["cells"]:
        for arm in ARMS:
            key = row["size"],row["seed"],arm,row["fit"],row["metric"]
            if key in scores:
                require(abs(scores[key]-row[arm])<1e-12,"ARI mismatch")
    for fit in ("common","own"):
        gains = [scores[4416,s,"spatial",fit,"defect_ari"]-scores[4416,s,"baseline",fit,"defect_ari"]
                 for s in SEEDS]
        print(f"{fit}: 959 named, mean paired ARI difference {mean(gains):+.5f}")
    return hist


def verify_images(zip_path, root, ids):
    from PIL import Image
    import io
    locks = {r:read(root/f"work/{r}/input_seal.json")["array_sha256"] for r in ROLES}
    with ZipFile(zip_path) as z:
        entries = list(csv.DictReader(io.StringIO(z.read("images/index.csv").decode())))
        require([r["sample_id"] for r in entries]==sum(ids.values(),[]), "Image order differs")
        xml = 0
        for row in entries:
            sid, role = row["sample_id"],row["role"]
            require(ids[role][int(row["order"])-1]==sid, "Source role mismatch")
            array = z.read(f"images/{role}/view/arrays/{sid}.npy")
            require(sha256(array).hexdigest()==locks[role][sid]==row["npy_sha256"], "NPY hash mismatch")
            tiff = z.read(f"images/receipt/{sid}.tif")
            require(sha256(tiff).hexdigest()==row["tiff_sha256"], "TIFF hash mismatch")
            with Image.open(io.BytesIO(tiff)) as image:
                np.testing.assert_array_equal(np.asarray(image),np.load(io.BytesIO(array),allow_pickle=False))
            if row["xml_sha256"]:
                raw = z.read(f"images/receipt/{sid}.xml")
                require(sha256(raw).hexdigest()==row["xml_sha256"],"XML hash mismatch")
                xml += 1
        require(xml==2474 and len(z.namelist())==len(entries)*2+xml+2, "Image archive coverage differs")
    print("Verified 7,361 TIFF/array pairs and 2,474 XML files")


def replay(root, output=None, images=None):
    checksum_folder(root)
    ids = split_replay(root)
    full = (root/"software/frozen-source.zip").is_file()
    sizes = (1104,2208,4416) if full else (4416,)
    predicted, gaps, summary, losses = endpoints(root,ids,sizes)
    clusters = score(root,ids,predicted,gaps)
    exports = {"checkpoints/endpoints.csv":summary, "logs/loss_by_update.csv":losses,
               "predictions/cluster_counts.csv":clusters}
    for name, records in exports.items():
        if output:
            require(full, "Export all sizes together")
            dest = output/name
            dest.parent.mkdir(exist_ok=True,parents=True)
            with dest.open("xb") as f:
                f.write(csv_bytes(records))
        else:
            stored = rows(SUP/name)
            if not full:
                stored = [{k:v for k,v in item.items() if k=="update" or k.startswith("u276-n4416-")}
                          for item in stored] if name.startswith("logs") else [r for r in stored if r["size"]=="4416"]
            require(csv_bytes(stored)==csv_bytes(records),f"Aggregate differs: {name}")
    print("Verified split 4416/736/2209, nested prefixes and recorded group separation")
    print(len(summary),"endpoints,",sum(r["feature_bytes"] for r in summary),"feature bytes,",
          sum(len(y) for y in predicted.values()),"final assignments,",len(predicted)*2,"ARI checks")
    if images:
        verify_images(images,root,ids)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path,help="Extracted core6 or archive18 directory")
    p.add_argument("--images",type=Path,help="Optional sealed 03-images.zip")
    p.add_argument("--write-aggregates",type=Path,help="New location for 3 aggregate CSV files")
    args=p.parse_args()
    replay(args.root.resolve(),args.write_aggregates,args.images)
