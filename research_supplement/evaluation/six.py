"""Recover the six RC-M01 endpoints from numerical arrays only, without any image identifiers."""
import argparse
from hashlib import sha256
from io import BytesIO
from itertools import product
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from research_supplement.data import download
from research_supplement.evaluation.export import CONFIG, csv_bytes
from research_supplement.evaluation.replay import (
    ROOT, SUP, HOME, SEEDS, ARMS, read, require, rows, nearest, replay,
)

INDEX = SUP/"checkpoints/six_encrypted.csv"
REMOTE = download.REMOTE.replace("/data/ciphertext","/checkpoints/ciphertext")
FITS = (("common",1104),("own",4416))


def filename(seed,arm,scope):
    return f"n4416-s{seed}-{arm}-{scope}.npz.age"


def numeric(pair,seed,arm):
    """Preserve all numeric values and their order, omitting IDs, labels and legacy metadata."""
    train = pair/"work/train/run"/f"seed{seed}-n4416"
    pred = pair/"work/final/inference/run"/f"u276-n4416-s{seed}-{arm}.npz"
    with np.load(train/(arm+"_clusters.npz"),allow_pickle=False) as own, \
         np.load(train/(arm+"_common.npz"),allow_pickle=False) as common, \
         np.load(pred,allow_pickle=False) as final:
        fit = dict(features=own["features"],common_centers=common["centers"],own_centers=own["centers"],
                   common=common["assignments"],own=own["assignments"])
        query = {k:final[k] for k in ("features","common","own")}
    return {"train":fit,"final":query}


def pack(packet,out,recipients,age):
    require(not out.is_relative_to(ROOT) and not out.is_relative_to(packet),"Use a new private directory")
    replay(packet)
    out.mkdir(parents=True,mode=0o700,exist_ok=False)
    records = []
    for seed,arm in product(SEEDS,ARMS):
        for scope,values in numeric(packet,seed,arm).items():
            raw = BytesIO()
            np.savez_compressed(raw,**values)
            data = subprocess.run([age,"--encrypt","-R",recipients],input=raw.getvalue(),
                                  stdout=subprocess.PIPE,check=True).stdout
            name = filename(seed,arm,scope)
            (out/name).write_bytes(data)
            records.append(dict(seed=seed,model=arm,scope=scope,file=name,bytes=len(data),
                                sha256=sha256(data).hexdigest()))
    (out/INDEX.name).write_bytes(csv_bytes(records))
    print("Encrypted six-model numerical subset:",sum(r["bytes"] for r in records),"bytes")


def retrieve(out,local):
    require(not out.is_relative_to(ROOT),"Use a destination outside Git")
    out.mkdir(parents=True,exist_ok=True,mode=0o700)
    for record in rows(INDEX):
        path = out/record["file"]
        require(path.parent==out and path.name==filename(int(record["seed"]),record["model"],record["scope"]),
                "Unexpected packet path")
        if not path.exists():
            data = download.obtain(record,local,remote=REMOTE)
            with path.open("xb") as f:
                f.write(data)
        require(download.matches(path,record),"Encrypted endpoint checksum differs")
        print(path.name,"verified",flush=True)


def verify(source,identity,age,extract,refit_centers,packet):
    records = {r["file"]:r for r in rows(INDEX)}
    names = {filename(s,a,t) for s,a,t in product(SEEDS,ARMS,("train","final"))}
    require(set(records)==names and all(download.matches(source/k,records[k]) for k in names),
            "Expected 12 complete ciphertexts")
    if extract:
        require(not extract.is_relative_to(ROOT) and not extract.exists(),"Use a new external directory")
    if packet:
        replay(packet)
    counts = {(int(r["seed"]),r["model"],r["fit"]):r for r in rows(HOME/"occupancy.csv")
              if r["size"]=="4416" and r["metric"]=="ari"}
    feature_bytes,final_n,worst = 0,0,0.
    temp_dir = extract.parent if extract else None
    with TemporaryDirectory(dir=temp_dir) as tmp:
        for seed,arm in product(SEEDS,ARMS):
            original = numeric(packet,seed,arm) if packet else None
            pair = {}
            for scope,n in (("train",4416),("final",2209)):
                name = filename(seed,arm,scope)
                data = subprocess.run([age,"--decrypt","-i",identity,source/name],
                                      stdout=subprocess.PIPE,check=True).stdout
                with np.load(BytesIO(data),allow_pickle=False) as archive:
                    keys = {"features","common","own"}
                    if scope=="train":
                        keys.update(("common_centers","own_centers"))
                    require(set(archive.files)==keys,"Unexpected array keys")
                    values = {k:archive[k] for k in keys}
                if original:
                    for k,v in values.items():
                        np.testing.assert_array_equal(v,original[scope][k],strict=True)
                x = values["features"]
                require(x.shape==(n,512) and x.dtype==np.float32,"Unexpected feature size")
                np.testing.assert_allclose(np.linalg.norm(x,axis=1),1,atol=1e-6,rtol=0)
                feature_bytes += x.nbytes
                pair[scope] = values
                if extract:
                    (Path(tmp)/name.removesuffix(".age")).write_bytes(data)
            train,test = pair["train"],pair["final"]
            for fit,n in FITS:
                centers = train[fit+"_centers"]
                nearest(train["features"][:n],centers,train[fit])
                result,gap = nearest(test["features"],centers,test[fit])
                final_n += len(result)
                r = counts[seed,arm,fit]
                sizes = sorted(np.bincount(result,minlength=9),reverse=True)
                require(sizes==[int(r[f"n{i}"]) for i in range(1,10)] and
                        abs(np.median(gap)-float(r["gap2_median"]))<1e-12,"Published geometry differs")
                if refit_centers:
                    from research_supplement.evaluation.centers import refit
                    worst = max(worst,refit(train["features"][:n],centers,train[fit],read(CONFIG)))
        require(feature_bytes==81408000 and final_n==26508,"Incomplete comparison")
        if extract:
            Path(tmp).rename(extract)
    print("6 endpoints, 81408000 feature bytes, 12 center sets, 26508 final assignments verified")
    if refit_centers:
        print(f"12 fits using training features only, max center error {worst:.9g}")
    if packet:
        print("All numerical arrays are identical to the independently held original packet.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action",required=True)
    a = sub.add_parser("pack",help="Custodian export from the verified local 01 or 02 packet")
    for name in ("packet","out","recipients"):
        a.add_argument(name,type=Path)
    a.add_argument("--age",default="age")
    d = sub.add_parser("download")
    d.add_argument("out",type=Path)
    d.add_argument("--from-checkout",type=Path)
    v = sub.add_parser("verify")
    v.add_argument("source",type=Path)
    v.add_argument("--identity",type=Path,required=True)
    v.add_argument("--age",default="age")
    v.add_argument("--extract",type=Path,help="Optional new directory for the plaintext NPZ files")
    v.add_argument("--refit",action="store_true",help="Also rerun K-means on the training prefixes")
    v.add_argument("--packet",type=Path,help="Optional extracted 01 or 02 for element-wise verification")
    args = p.parse_args()
    os.umask(0o077)
    if args.action=="pack":
        pack(args.packet.resolve(),args.out.resolve(),args.recipients,args.age)
    elif args.action=="download":
        retrieve(args.out.resolve(),args.from_checkout)
    else:
        verify(args.source,args.identity,args.age,args.extract.resolve() if args.extract else None,
               args.refit,args.packet.resolve() if args.packet else None)
