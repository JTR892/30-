"""Reproduce RC-M01 from the collaborator ZIP files, without an encryption key."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from research_supplement.data.views import META, ordered_files, verify
from research_supplement.evaluation.frozen import save as save_frozen_evidence
from research_supplement.evaluation.replay import ROOT, require, replay
from research_supplement.verify import digest

PACKETS = {"core": ("01-core6.zip", "core6"), "all": ("02-archive18.zip", "archive18")}
VOLUMES = [f"03-views-{i:02d}.zip" for i in range(1, 33)]
SUMS = "00-SHA256SUMS.txt"
RELEASES = "repos/JTR892/30-/releases"


def download(folder, names):
    """Use the reviewer's existing GitHub CLI session. Read only this project's draft."""
    gh = ["gh", "api", "--hostname", "github.com"]
    data = json.loads(subprocess.check_output([*gh, RELEASES + "?per_page=100"]))
    drafts = [d for d in data if d["draft"] and (d["name"] or "").startswith("RC-M01 ")]
    require(len(drafts) == 1, "Expected one RC-M01 draft visible to this GitHub account")
    endpoint = RELEASES + "/" + str(int(drafts[0]["id"])) + "/assets?per_page=100"
    records = json.loads(subprocess.check_output([*gh, endpoint]))
    assets = {f["name"]: f for f in records if f["state"] == "uploaded"}
    for name in [SUMS, *names]:
        require(name in assets, "Missing draft attachment: " + name)
        file = folder / name
        record = assets[name]
        if not file.exists():
            cmd = [*gh, RELEASES + "/assets/" + str(int(record["id"])),
                   "-H", "Accept: application/octet-stream"]
            with TemporaryDirectory(dir=folder) as tmp:
                part = Path(tmp) / name
                with part.open("xb") as w:
                    subprocess.run(cmd, stdout=w, check=True)
                require(part.stat().st_size == record["size"] and
                        "sha256:" + digest(part) == record["digest"], "Download differs: " + name)
                part.rename(file)
        require("sha256:" + digest(file) == record["digest"], "Local file differs: " + name)
        print(name, "matches GitHub", flush=True)


def check_files(folder, names):
    sums = folder / SUMS
    if sums.is_file():
        expected = {f: h for h, f in (line.split("  ", 1) for line in sums.read_text().splitlines())}
        for name in names:
            require(name in expected and digest(folder / name) == expected[name],
                    "Incorrect ZIP checksum: " + name)
        print(len(names), "attachment digests match", flush=True)
    else:
        print("No external checksum file. Checking the original internal records only.")


def restore_packet(archive, root):
    if not root.exists():
        with TemporaryDirectory(dir=root.parent) as tmp, ZipFile(archive) as z:
            dest = Path(tmp) / root.name
            for name in z.namelist():
                require((Path(tmp) / name).resolve().is_relative_to(dest), "Invalid archive path")
            z.extractall(tmp)
            dest.rename(root)
    replay(root)
    save_frozen_evidence(root)


def restore_views(folder, out, names, split_only):
    if not out.exists():
        with TemporaryDirectory(dir=out.parent) as tmp:
            dest = Path(tmp) / "views"
            with ZipFile(folder / names[0]) as z:
                require(z.namelist() == META, "Expected the seven anonymous manifests")
                z.extractall(dest)
            members = iter(ordered_files(dest))
            for name in names[1:]:
                with ZipFile(folder / name) as z:
                    require(z.namelist() == [next(members, None) for _ in z.infolist()],
                            "Incorrect image order in " + name)
                    z.extractall(dest)
            require(split_only or next(members, None) is None, "Some model inputs are missing")
            verify(dest, manifests_only=split_only)
            dest.rename(out)
    else:
        verify(out, manifests_only=split_only)
    print("Partition records:", out / "configs/split.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="Directory of unencrypted review ZIPs, outside Git")
    p.add_argument("task", choices=[*PACKETS, "split", "images"])
    p.add_argument("--download", action="store_true", help="Download with a signed-in collaborator's gh CLI")
    args = p.parse_args()
    folder = args.folder.expanduser().resolve()
    require(not folder.is_relative_to(ROOT), "Keep attachments outside the repository")
    os.umask(0o077)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    root = folder / "rc-m01"
    root.mkdir(mode=0o700, exist_ok=True)
    names = [PACKETS[args.task][0]] if args.task in PACKETS else (
        VOLUMES[:1] if args.task == "split" else VOLUMES)
    if args.download:
        download(folder, names)
    check_files(folder, names)
    if args.task in PACKETS:
        archive, subdir = PACKETS[args.task]
        restore_packet(folder / archive, root / subdir)
    else:
        restore_views(folder, root / args.task, names, args.task == "split")


if __name__ == "__main__":
    main()
