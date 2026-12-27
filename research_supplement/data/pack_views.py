"""Custodian export: package only immutable model views, anonymous partitions and input seals."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import file_digest, sha256
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

from research_supplement.data.views import META, ROOT, ROLES, ordered_files, require
from research_supplement.evaluation.replay import checksum_folder, split_replay

LIMIT = 220 * 1024**2


def volumes(source, paths):
    yield "manifests", META
    for role in ROLES:
        files, size = [], 0
        for name in paths:
            if not name.startswith(role+"/"):
                continue
            length = (source/name).stat().st_size
            if files and size+length > LIMIT:
                yield role, files
                files, size = [], 0
            files.append(name)
            size += length
        yield role, files


def pack(packet, source, out, recipients, age):
    require(not any(out.is_relative_to(parent) for parent in (ROOT,packet,source)),
            "Choose a new private directory outside the repository and the archives")
    checksum_folder(packet)
    split_replay(packet)
    out.mkdir(parents=True,exist_ok=False,mode=0o700)
    with TemporaryDirectory(dir=out.parent) as workspace:
        temp = Path(workspace)
        for f in META:
            src = packet/f if f.startswith("configs/") else packet/"work"/f
            (temp/f).parent.mkdir(parents=True,exist_ok=True)
            (temp/f).write_bytes(src.read_bytes())
        paths = ordered_files(temp)

        def seal(task):
            i, (role,names) = task
            name = f"rc-m01-{i:02d}.zip.age"
            plain = temp/f"{i:02d}.zip"
            with ZipFile(plain,"x") as z:
                for member in names:
                    if role=="manifests":
                        data = (temp/member).read_bytes()
                    else:
                        data = (source/member).read_bytes()
                        require(sha256(data).hexdigest()==paths[member],"Array differs from original input")
                    z.writestr(ZipInfo(member),data,compress_type=ZIP_DEFLATED,compresslevel=1)
            dest = out/name
            subprocess.run([age,"--encrypt","-R",recipients,"-o",dest,plain],check=True)
            plain.unlink()
            with dest.open("rb") as f:
                digest = file_digest(f,"sha256").hexdigest()
            return dict(filename=name,role=role,images=0 if i==1 else len(names),
                        bytes=dest.stat().st_size,sha256=digest)

        with ThreadPoolExecutor(max_workers=4) as pool, (out/"encrypted_parts.csv").open("x",newline="") as f:
            table = csv.DictWriter(f,fieldnames=("filename","role","images","bytes","sha256"),lineterminator="\n")
            table.writeheader()
            for item in pool.map(seal,enumerate(volumes(source,paths),1)):
                table.writerow(item)
                print(item["filename"],item["role"],item["images"],item["bytes"],flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("packet","source","out","recipients"):
        cli.add_argument(name,type=lambda p: Path(p).resolve())
    cli.add_argument("--age",default="age")
    os.umask(0o077)
    pack(**vars(cli.parse_args()))
