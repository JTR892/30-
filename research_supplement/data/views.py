"""Restore the encrypted RC-M01 model inputs, in their original order, outside Git."""
import argparse
from collections import Counter
from itertools import combinations
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from research_supplement.data.receipt import ROOT, check_file, read
from research_supplement.evaluation.export import CONFIG, ROLES
from research_supplement.evaluation.replay import rows, require

PLAN = Path(__file__).with_name("encrypted_parts.csv")
SIZE = dict(train=4416, calibration=736, final=2209)
GROUPS = dict(train=327, calibration=328, final=980)
META = ["configs/split.csv"] + [role+"/"+name for role in ROLES
                               for name in ("input_seal.json", "view/samples.csv")]


def ordered_files(folder):
    """Validate all three anonymous manifests and the component/order relation."""
    split = rows(folder/"configs/split.csv")
    require(Counter(r["role"] for r in split)==SIZE,"Unexpected split sizes")
    seen, groups, paths = set(), [], {}
    for role in ROLES:
        view = folder/role/"view"
        manifest = view/"samples.csv"
        lock = read(folder/role/"input_seal.json")
        check_file(CONFIG, lock["plan_sha256"])
        check_file(manifest,lock["manifest_sha256"])
        data = rows(manifest)
        require(lock["role"]==role and lock["study_id"]=="RC-M01" and
                len(data)==SIZE[role]==lock["count"]==len(lock["array_sha256"]), "Invalid input seal")
        included = [r for r in split if r["role"]==role]
        group = {r["component"] for r in included}
        require(len(group)==GROUPS[role],"Recorded group count")
        groups.append(group)
        for pos,(m,r) in enumerate(zip(data,included),1):
            sid = m["sample_id"]
            require(re.fullmatch(r"[a-z]_[0-9a-f]{32}",sid) and sid not in seen and
                    m["array_file"]==f"arrays/{sid}.npy" and sid==r["sample_id"] and
                    int(r["order"])==pos and r["source_film"]==r["physical_weld"]=="unknown" and
                    all(int(r[f"train_{n}"])==(role=="train" and pos<=n) for n in (1104,2208,4416)),
                    "Unexpected order, identifier, membership or provenance")
            seen.add(sid)
            paths[role+"/view/"+m["array_file"]] = lock["array_sha256"][sid]
    require(all(x.isdisjoint(y) for x,y in combinations(groups,2)),"Recorded group crossing")
    return paths


def verify(folder, packet=None, manifests_only=False):
    paths = ordered_files(folder)
    if packet:
        for f in META:
            src = packet/f if f.startswith("configs/") else packet/"work"/f
            require((folder/f).read_bytes()==src.read_bytes(),"Manifest does not match the model archive")
    expected = set(META) if manifests_only else set(META) | set(paths)
    actual = {f.relative_to(folder).as_posix() for f in folder.rglob("*")
              if f.is_file() and f.name!=".DS_Store"}
    require(actual==expected,"Unexpected or missing files in the restored dataset")
    if packet:
        print("All seven private manifests match the supplied model archive.")
    if manifests_only:
        print("Verified 7361 distinct IDs: 4416 train, 736 calibration, 2209 final.")
        print("Recorded groups: 327, 328, 980. Intersections: 0. Image arrays were not loaded.")
        return
    total = 0
    for name,digest in paths.items():
        file = folder/name
        check_file(file,digest)
        x = np.load(file,allow_pickle=False)
        require(x.ndim==2 and x.dtype==np.uint16,"Expected uint16 grayscale")
        total += file.stat().st_size
    print("Verified 4416 train, 736 calibration, 2209 final, 7361 distinct IDs and all NPY digests.")
    print("Recorded-group intersections: 0. NPY bytes:",total)


def unpack(source, target, identity, age, packet, manifests_only=False):
    require(not target.is_relative_to(ROOT) and not target.is_relative_to(source),
            "Choose a new private output directory outside the repository and downloads")
    parts = rows(PLAN)
    require(sum(int(r["images"]) for r in parts)==sum(SIZE.values()),"Incomplete ciphertext inventory")
    if manifests_only:
        parts = parts[:1]
    for i,r in enumerate(parts,1):
        name = f"rc-m01-{i:02d}.zip.age"
        require(r["filename"]==name and (source/name).stat().st_size==int(r["bytes"]),"Missing or truncated part")
        check_file(source/name,r["sha256"])
    print(len(parts),"encrypted files match the public checksums",flush=True)
    target.parent.mkdir(exist_ok=True,parents=True)
    require(not target.exists(),"Destination already exists")
    with TemporaryDirectory(dir=target.parent) as temp:
        dest = Path(temp)/"images"
        for i,r in enumerate(parts):
            archive = Path(temp)/"part.zip"
            subprocess.run([age,"--decrypt","-i",identity,"-o",archive,source/r["filename"]],check=True)
            with ZipFile(archive) as z:
                if i==0:
                    require(z.namelist()==META and r["role"]=="manifests","Invalid metadata member list")
                    z.extractall(dest)
                    members = iter(ordered_files(dest))
                else:
                    selected = [next(members) for _ in range(int(r["images"]))]
                    require(z.namelist()==selected and all(f.startswith(r["role"]+"/") for f in selected),
                            "The partition or sequence of the arrays differs")
                    z.extractall(dest)
            archive.unlink()
        if not manifests_only:
            require(next(members,None) is None,"Incomplete image order")
        verify(dest,packet,manifests_only)
        dest.rename(target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cli = p.add_subparsers(dest="op",required=True)
    extract = cli.add_parser("unpack",help="Authenticate the parts, decrypt, restore and verify")
    extract.add_argument("source",type=Path,help="Directory of encrypted parts")
    extract.add_argument("target",type=Path,help="New directory for the restored views")
    extract.add_argument("--identity",type=Path,required=True,help="Private age identity file")
    extract.add_argument("--age",default="age",help="age executable")
    verify_cli = cli.add_parser("verify",help="Verify an already restored set")
    verify_cli.add_argument("target",type=Path)
    for sub in (extract,verify_cli):
        sub.add_argument("--packet",type=Path,help="Optional extracted core6 or archive18 root")
        sub.add_argument("--manifests-only",action="store_true",help="Check just the split and input records (volume 01)")
    args = p.parse_args()
    os.umask(0o077)
    if args.op=="verify":
        verify(args.target.resolve(),args.packet,args.manifests_only)
    else:
        unpack(args.source.resolve(),args.target.resolve(),args.identity,args.age,args.packet,args.manifests_only)


if __name__=="__main__":
    main()
