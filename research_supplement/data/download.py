"""Download the authenticated RC-M01 ciphertext only. Standard-library Python 3.12."""
import argparse
from collections import defaultdict
import csv
from hashlib import file_digest, sha256
from http.client import IncompleteRead
import os
from pathlib import Path
import re
import ssl
import time
from urllib.request import urlopen
from urllib.error import HTTPError, URLError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BRANCH = "rc-m01-data-v1"
REMOTE = f"https://raw.githubusercontent.com/JTR892/30-/{BRANCH}/research_supplement/data/ciphertext"


def read(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def index():
    volumes = read(HERE/"encrypted_parts.csv")
    by_volume = defaultdict(list)
    for block in read(HERE/"blocks.csv"):
        by_volume[block["volume"]].append(block)
    if [r["filename"] for r in volumes]!=list(by_volume) or len(volumes)!=32:
        raise ValueError("Inconsistent volume list")
    for i,vol in enumerate(volumes,1):
        name = f"rc-m01-{i:02d}.zip.age"
        blocks = by_volume[vol["filename"]]
        if vol["filename"]!=name or sum(int(b["bytes"]) for b in blocks)!=int(vol["bytes"]):
            raise ValueError("Inconsistent volume size or filename")
        for seq,b in enumerate(blocks,1):
            if (b["file"]!=f"{name}.{seq:03d}" or not 0<int(b["bytes"])<=12599982 or
                    not re.fullmatch("[0-9a-f]{64}",b["sha256"])):
                raise ValueError("Inconsistent block index")
    return volumes, by_volume


def matches(file, record):
    if not file.is_file() or file.stat().st_size!=int(record["bytes"]):
        return False
    with file.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()==record["sha256"]


def obtain(block, local, remote=None):
    name = block["file"]
    if local:
        data = (local/name).read_bytes()
    else:
        attempts = 8
        for attempt in range(attempts):
            try:
                with urlopen(f"{remote or REMOTE}/{name}",timeout=120) as response:
                    data = response.read(int(block["bytes"])+1)
                break
            except (TimeoutError,URLError,ConnectionError,IncompleteRead) as exc:
                if isinstance(exc,HTTPError) and exc.code not in (408,429,500,502,503,504):
                    raise
                if attempt+1==attempts or isinstance(getattr(exc,"reason",None),ssl.SSLCertVerificationError):
                    raise
                hint = exc.headers.get("Retry-After","") if isinstance(exc,HTTPError) else ""
                delay = max(min(3*2**attempt,60),int(hint) if hint.isdigit() else 0)
                print(name, f"interrupted. Retrying in {delay}s ({attempt+2}/{attempts})",flush=True)
                time.sleep(delay)
    if len(data)!=int(block["bytes"]) or sha256(data).hexdigest()!=block["sha256"]:
        raise ValueError("Ciphertext block failed integrity check: "+name)
    return data


def assemble(dest, source=None, manifests_only=False):
    if dest.is_relative_to(ROOT):
        raise ValueError("Use a destination outside the repository")
    volumes, parts = index()
    if manifests_only:
        volumes = volumes[:1]
    dest.mkdir(parents=True,exist_ok=True,mode=0o700)
    for vol in volumes:
        output = dest/vol["filename"]
        if output.exists():
            if not matches(output,vol):
                raise ValueError("Move the mismatched local file before resuming: "+output.name)
            print(output.name,"previously completed, verified",flush=True)
            continue
        tmp = dest/(output.name+".partial")
        with tmp.open("a+b") as f:
            f.seek(0)
            for block in parts[output.name]:
                position = f.tell()
                data = f.read(int(block["bytes"]))
                if data and sha256(data).hexdigest()==block["sha256"]:
                    continue
                f.truncate(position)
                f.seek(position)
                f.write(obtain(block,source))
                f.flush()
        if not matches(tmp,vol):
            raise ValueError("Final volume digest differs: "+output.name)
        tmp.rename(output)
        print(output.name,"verified",vol["bytes"],"bytes",flush=True)
    print(len(volumes), "encrypted volume(s) verified. No private key was used.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path,help="Private directory outside Git")
    p.add_argument("--from-checkout",type=Path,help="Use the ciphertext directory from a data branch checkout")
    p.add_argument("--manifests-only",action="store_true",help="Download just the split and input records (volume 01)")
    args = p.parse_args()
    os.umask(0o077)
    assemble(args.destination.resolve(),args.from_checkout,args.manifests_only)
