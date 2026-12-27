"""Recover the recorded code and image-only views in an empty, private directory."""
import argparse
from contextlib import nullcontext
import os
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile

from research_supplement.evaluation.replay import checksum_folder, split_replay, SUP, ROOT, ROLES, read, require


def stage(packet, images, target):
    if target.is_relative_to(ROOT) or target.is_relative_to(packet):
        raise ValueError("Use a new private directory outside the repository and archive")
    checksum_folder(packet)
    ids = split_replay(packet)
    target.mkdir(mode=0o700,parents=True,exist_ok=False)
    with ZipFile(packet/"software/frozen-source.zip") as z:
        for line in (SUP/"environment/frozen-source.sha256").read_text().splitlines():
            expected, rel = line.split("  ",1)
            data = z.read(rel)
            require(sha256(data).hexdigest()==expected,"Code mismatch: "+rel)
            path = target/rel
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data)
    # A decrypted image-only distribution is sufficient. No source names or XML are needed.
    if images.is_dir():
        from research_supplement.data.views import verify
        verify(images,packet)
    with (nullcontext() if images.is_dir() else ZipFile(images)) as z:
        for role in ROLES:
            folder = target/"work"/role
            (folder/"view/arrays").mkdir(parents=True)
            for file in ["input_seal.json","view/samples.csv"]:
                copyfile(packet/"work"/role/file,folder/file)
            hashes = read(folder/"input_seal.json")["array_sha256"]
            for sid in ids[role]:
                rel = f"view/arrays/{sid}.npy"
                data = (images/role/rel).read_bytes() if z is None else z.read(f"images/{role}/{rel}")
                require(sha256(data).hexdigest()==hashes[sid],"Pixel cache mismatch")
                (folder/rel).write_bytes(data)
    (target/"evidence").mkdir()
    for file in ["allocation.json","split_verification.json"]:
        copyfile(packet/"evidence"/file, target/"evidence"/file)
    print("Staged original code, 7361 sealed image arrays and original split receipts. No fitted models copied.")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("packet","images","target"):
        cli.add_argument(key,type=lambda s: Path(s).resolve())
    os.umask(0o077)
    stage(**vars(cli.parse_args()))
