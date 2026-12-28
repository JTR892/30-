"""Public, read-only RC-M01 audit. Python 3.12 standard library suffices."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from hashlib import file_digest
from itertools import product
import json
from math import comb, isfinite
from pathlib import Path
from string import hexdigits
from statistics import mean
from zipfile import ZipFile

from scripts.verify_receipt_main_counts import verify
from scripts.verify_boundary import verify as boundary
from scripts.boundary_analysis import HOME, ROOT, DOCS, read, SIZES, SEEDS, ARMS, FITS
from scripts.witw.tables import selected_files
from research_supplement.data.download import index as transfer_index, matches

HERE = ROOT / "research_supplement"


def check(condition, name):
    if not condition:
        raise ValueError(f"Verification failed: {name}")


def digest(file):
    with file.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def proof():
    rows = (HERE/"SHA256SUMS").read_text().splitlines()
    listed = set()
    for line in rows:
        hexdigest, f = line.split("  ",1)
        check(f not in listed and (ROOT/f).resolve().is_relative_to(ROOT), f)
        listed.add(f)
        check(digest(ROOT/f)==hexdigest,f)
    blocks = HERE/"data/ciphertext"
    features = HERE/"checkpoints/ciphertext"
    expected = {p.relative_to(ROOT).as_posix() for p in HERE.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts and p.name not in ("SHA256SUMS",".DS_Store")
                and not p.is_relative_to(blocks) and not p.is_relative_to(features)}
    check(expected<=listed,"supplement checksum coverage")
    print(len(rows),"public SHA-256 digests verified")
    _, groups = transfer_index()
    files = {b["file"]:b for group in groups.values() for b in group}
    check(len(files)==408,"transport index")
    models = read(HERE/"checkpoints/six_encrypted.csv")
    expected_names = [f"n4416-s{s}-{a}-{view}.npz.age" for s,a,view in product(SEEDS,ARMS,("train","final"))]
    check([r["file"] for r in models]==expected_names and sum(int(r["bytes"]) for r in models)==73194352,
          "six model inventory")
    for folder, records in ((blocks,files),(features,{r["file"]:r for r in models})):
        if folder.is_dir():
            check({p.name for p in folder.iterdir() if p.name!=".DS_Store"}==set(records),"block filenames")
            for name, meta in records.items():
                check(matches(folder/name,meta),name)
            print(len(records),folder.parent.name,"encrypted files verified")


def check_splits(result):
    counts = result["reference_counts"]
    partition = read(HERE/"configs/splits.csv")
    check([r["role"] for r in partition]==["train","calibration","final"],"roles")
    check([int(r["recorded_components"]) for r in partition]==[327,328,980],"component counts")
    for r in partition:
        g = counts["train_4416" if r["role"]=="train" else r["role"]]
        check(int(r["image_count"])==sum(g.values())==int(r["named_defect"])+int(r["good_reference"])
              and int(r["good_reference"])==g["无缺陷"],"support by role")
    sizes = read(HERE/"configs/nested.csv")
    check([int(r["prefix"]) for r in sizes]==list(SIZES),"training sizes")
    for row in sizes:
        r = {k:int(v) for k,v in row.items()}
        size = r["prefix"]
        g = counts[f"train_{size}"]
        check(size==r["own_fit"]==sum(g.values())==r["good_reference"]+r["named_defect"]
              and g["无缺陷"]==r["good_reference"] and r["common_fit"]==1104 and
              r["updates"]*r["batch_size"]==size*r["exposures_per_image"]==4416,"training prefix")
    receipt = {(r["stage"],r["unit"]):int(r["count"]) for r in read(HERE/"data/receipt_counts.csv")}
    for k in ("tiff_files","distinct_pixels"):
        check(receipt["received",k]==receipt["eligible",k]+receipt["held",k],k)
    check(sum(receipt[stage,"eligible_contents"] for stage in
              ("development_linked","excluded_old_evaluation","reserved"))==
          receipt["strict","distinct_pixels"],"ledger")
    check(receipt["strict","distinct_pixels"]+receipt["excluded_xml_variant","distinct_pixels"]==
          receipt["eligible","distinct_pixels"],"XML variant exclusion")
    check(sum(int(r["image_count"]) for r in partition)==receipt["RC-M01","distinct_pixels"]==7361,
          "total content count")
    parts = read(HERE/"data/encrypted_parts.csv")
    totals = Counter()
    check([r["role"] for r in parts]==["manifests"]+["train"]*12+["calibration"]*5+["final"]*14,
          "volume order")
    for i, part in enumerate(parts,1):
        check(part["filename"]==f"rc-m01-{i:02d}.zip.age" and int(part["bytes"])>0
              and len(part["sha256"])==64 and all(x in hexdigits for x in part["sha256"]),
              "volume index")
        totals[part["role"]] += int(part["images"])
    check(dict(totals)=={"manifests":0,**{r["role"]:int(r["image_count"]) for r in partition}}
          and sum(int(r["bytes"]) for r in parts)==4952036175, "encrypted inventory")
    print(len(parts),"ciphertext inventory entries, 7361 images (no decryption in this check)")


def check_training():
    steps = read(HERE/"logs/loss_by_update.csv")
    runs = read(HERE/"checkpoints/endpoints.csv")
    grid = list(product(SIZES, SEEDS, ARMS))
    check([int(row["update"]) for row in steps] == list(range(1,277)),"step order")
    check([(int(r["size"]),int(r["seed"]),r["model"]) for r in runs]==grid,"endpoints")
    check(len(steps[0]) == 19,"loss columns")
    for (size,seed,arm),r in zip(grid,runs):
        key = f"u276-n{size}-s{seed}-{arm}"
        series = [float(row[key]) for row in steps]
        check(all(map(isfinite,series)) and series[0]==float(r["first_loss"])
              and series[-1]==float(r["last_loss"]) and len(series)==int(r["steps"]),"loss "+key)
        check([int(r[k]) for k in ("exposures","train_rows","final_rows","feature_columns","center_sets","k")]
              == [4416,size,2209,512,2,9] and int(r["feature_bytes"])==(size+2209)*512*4,key)
    print("18 endpoints, 4968 optimizer losses, 7361 selected images")


def check_six(result, hist):
    """Check the public index against independent counts, endpoint metadata and the paper."""
    runs = [r for r in read(HERE/"checkpoints/endpoints.csv") if r["size"] == "4416"]
    features = read(HERE/"evaluation/six_features.csv")
    centers = read(HERE/"evaluation/six_centers.csv")
    scores = {(r["seed"], arm, r["fit"], r["metric"]): r[arm]
              for r in result["cells"] if r["size"] == 4416 for arm in ARMS}
    check(len(features) == len(runs) == 6 and len(centers) == 12, "six endpoints")
    for i, (row, run) in enumerate(zip(features, runs)):
        seed, arm = int(run["seed"]), run["model"]
        key = f"u276-n4416-s{seed}-{arm}"
        check(row["endpoint"] == key and row["model"] == arm and int(row["seed"]) == seed, key)
        for split in ("train", "final"):
            n = int(run[split+"_rows"])
            check([row[split+"_"+k] for k in ("rows", "cols", "dtype", "nbytes")] ==
                  [str(n), "512", "<f4", str(n*512*4)], "feature shape "+key)
            check(1-1e-6 <= float(row[split+"_l2_min"]) <= float(row[split+"_l2_max"]) <= 1+1e-6,
                  "normalized features "+key)
        for fit, c in zip(("common", "own"), centers[2*i:2*i+2]):
            check(c["endpoint"] == key and c["fit"] == fit and
                  int(c["fit_rows"]) == (1104 if fit == "common" else 4416), "center scope "+key)
            check([c[k] for k in ("rows", "cols", "dtype", "nbytes")] ==
                  ["9", "512", "<f4", "18432"], "center layout "+key)
            check(0 <= float(c["l2_min"]) <= float(c["l2_max"]) <= 1+1e-6, "center norms "+key)
            sizes = sorted((sum(int(r[label]) for label in result["reference_counts"]["final"])
                            for r in hist[4416,seed,arm,fit]), reverse=True)
            check(list(map(int, c["final_sizes_desc"].split())) == sizes and sum(sizes) == 2209 and
                  int(c["occupied_final"]) == sum(n > 0 for n in sizes), "occupancy "+key)
            check(float(c["ari_all_2209"]) == scores[seed,arm,fit,"ari"] and
                  float(c["ari_named_959"]) == scores[seed,arm,fit,"defect_ari"], "ARI "+key)
    groups = read(HERE/"configs/lineage_summary.csv")
    check([(r["scope"], int(r["contents"]), int(r["components"])) for r in groups] ==
          [("common_1104",1104,139), ("train",4416,327), ("calibration",736,328),
           ("final",2209,980), ("formal_total",7361,1635)], "record group summary")
    check(all(r["source_film_unknown"] == r["physical_weld_unknown"] == r["contents"]
              for r in groups), "physical source status")
    copies = read(HERE/"data/lineage_counts.csv")
    check([r["role"] for r in copies] == [r["scope"] for r in groups[1:]], "lineage roles")
    for c, g in zip(copies, groups[1:]):
        check(c["selected_contents"] == g["contents"] == c["physical_source_unverified"] and
              int(c["received_tiffs"]) == int(g["contents"]) + int(c["extra_identical_files"]),
              "crop and representative counts")
    for column in list(copies[0])[1:]:
        check(sum(int(r[column]) for r in copies[:3]) == int(copies[-1][column]), "total "+column)
    times = read(HERE/"configs/freeze_timeline.csv")
    check(len(times) == 17 and times[3]["event"] == "split_frozen" and
          times[3]["file"] == "evidence/allocation.json" and times[3]["field"] == "frozen_utc",
          "split receipt")
    for r in times:
        utc, local = (datetime.fromisoformat(r[k]) for k in ("utc", "beijing"))
        check(utc == local and utc.utcoffset() == timedelta(0) and local.utcoffset() == timedelta(hours=8),
              "timezone "+r["event"])
    check(all(a["utc"] < b["utc"] for a,b in zip(times,times[1:])), "event order")
    print("Six public endpoint summaries, 12 center sets, recorded groups and 17 timestamps checked")


def pair_counts(table, classes):
    def n2(items):
        return sum(comb(x,2) for x in items)
    heights = [sum(int(row[c]) for c in classes) for row in table]
    marginals = [sum(int(row[c]) for row in table) for c in classes]
    cells = [int(row[c]) for row in table for c in classes]
    check(min(cells)>=0 and marginals==list(classes.values()),"class margins")
    return dict(total_pairs=comb(sum(heights),2),reference_pairs=n2(marginals),
                cluster_pairs=n2(heights),joint_pairs=n2(cells))


def audit_scores():
    plan, archive, result = [json.loads(p.read_text(encoding="utf-8")) for p in (
        ROOT/"config/receipt_main.v1.json", DOCS/"receipt_main_pair_totals_20261204.json",
        DOCS/"receipt_main_results_20261204.json")]
    check_splits(result)
    check_training()
    hist = defaultdict(list)
    refs = result["reference_counts"]["final"]
    for row in read(HERE/"predictions/cluster_counts.csv"):
        hist[int(row["size"]),int(row["seed"]),row["model"],row["fit"]].append(row)
    check_six(result, hist)
    grid = list(product(SIZES,SEEDS,ARMS,FITS))
    check(set(hist)==set(grid),"contingency tables")
    calc = []
    for size,seed,model,fit in grid:
        tab = hist[size,seed,model,fit]
        check([int(r["rank"]) for r in tab]==list(range(1,10)),"cluster ranks")
        pop = [sum(int(r[k]) for k in refs) for r in tab]
        check(pop==sorted(pop,reverse=True),"occupancies")
        for metric in ("ari","defect_ari"):
            classes = {k:v for k,v in refs.items() if metric=="ari" or k!="无缺陷"}
            calc.append(dict(size=size,seed=seed,model=model,fit=fit,metric=metric,**pair_counts(tab,classes)))
    sort = lambda rows: sorted(rows,key=lambda r:tuple(r[k] for k in ("size","seed","model","fit","metric")))
    check(sort(calc)==sort(archive["rows"]),"72 reconstructed pair records")
    report = verify(plan,dict(study_id="RC-M01",rows=calc),result)
    print("36 contingency tables, 72 ARIs, 36 paired rows,",report["numeric_comparisons"],
          "numeric checks, max absolute difference",report["max_absolute_difference"])
    for fit in FITS:
        scores = [r["delta"] for r in result["cells"] if
                  r["size"]==4416 and r["metric"]=="defect_ari" and r["fit"]==fit]
        print(f"{fit}, named defects, mean paired difference {mean(scores):+.5f}")


def check_esm():
    n = 0
    with ZipFile(ROOT/"paper/ESM_2.zip") as z:
        files = {t+"/"+p.name:p for t,paths in selected_files().items() for p in paths}
        check(z.testzip() is None and len(z.namelist())==len(files)+2,"ESM2 members")
        for f,p in files.items():
            check(z.read(f)==p.read_bytes(),f)
            n += len(read(p))
        check((len(files),n)==(42,1880),"ESM2 counts")
    catalog = read(HERE/"figures/source_tables.csv")
    check(len(catalog)==len(files) and {r["member"] for r in catalog}==set(files),"ESM2 index")
    for row in catalog:
        src = files[row["member"]]
        check(src==ROOT/row["source"] and digest(src)==row["sha256"] and
              int(row["rows"])==len(read(src)),row["member"])
    print("ESM_2.zip: 42 source tables, 1880 data rows")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rebuilt",type=Path,help="Compare regenerated outputs to deposited files")
    args = p.parse_args()
    proof()
    audit_scores()
    boundary(HOME)
    check_esm()
    index = read(HERE/"figures/outputs.csv")
    inputs = read(HERE/"figures/inputs.csv")
    guide = (HERE/"README.md").read_text(encoding="utf-8")
    check(len(index)==23 and {r["item"] for r in inputs}=={r["item"] for r in index},"figure inventory")
    for r in inputs:
        script, function = r["entry"].split("#")
        check(digest(ROOT/r["source"])==r["sha256"],r["source"])
        check(f"def {function}(" in (ROOT/script).read_text(encoding="utf-8"),r["entry"])
    for r in index:
        check(digest(ROOT/r["deposited"])==r["sha256"],r["deposited"])
        check(r["sha256"] in guide and "](../"+r["deposited"]+")" in guide, "Output missing from README")
        if args.rebuilt:
            check(digest(args.rebuilt/r["output"])==r["sha256"],r["output"])
    for r in read(HERE/"figures/source_tables.csv"):
        check(r["sha256"] in guide and r["member"] in guide and "](../"+r["source"]+")" in guide,
              "ESM table missing from README")
    print(len(index),"outputs checked", "(including rebuild)" if args.rebuilt else "(deposited)")


if __name__=="__main__":
    main()
