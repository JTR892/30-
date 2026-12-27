"""Read the received files and sealed RC-M01 arrays. Write only to a new private directory."""
import argparse
import csv
import hashlib
import io
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STUDY = "receipt-main-20261204-r1"
PARENT = "receipt-holdout-20261202-r1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_file(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Changed archive member: {path.name}")


def check_raw(source, audit):
    def match(entry):
        rel, digest = entry
        path = (source / rel).resolve()
        if not path.is_relative_to(source):
            raise ValueError("Audit entry outside receipt")
        check_file(path, digest)
        return path.suffix.lower()

    files = {}
    for name, key, digest in (("images", "image_path", "file_sha256"),
                              ("xml_records", "xml_path", "xml_sha256")):
        with (audit / (name + ".jsonl")).open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                if row[key] in files:
                    raise ValueError("Repeated path in intake")
                files[row[key]] = row[digest]
    actual = {p.relative_to(source).as_posix() for p in source.rglob("*")
              if p.suffix.lower() in {".xml", ".tif", ".tiff"} and p.is_file() and not p.name.startswith("._")}
    if actual != files.keys():
        raise ValueError(f"Receipt changed: {len(actual-files.keys())} new, {len(files.keys()-actual)} missing")
    with ThreadPoolExecutor(max_workers=5) as pool:
        counts = Counter(pool.map(match, files.items()))
    print("Original byte checks", dict(counts), flush=True)
    return counts


def build(project, source, out):
    from PIL import Image

    if out.is_relative_to(ROOT) or out.is_relative_to(project) or out.is_relative_to(source):
        raise ValueError("Choose a restricted destination outside the source and repository")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    audit = project / "reports/audit/2026-11-29-v2"
    ledger = project / "reports/audit/2026-11-29-screening-v1/private_reference/content_groups.jsonl"
    reg = read(project / "reports/local" / PARENT / "registration.json")["inputs_sha256"]
    check_file(ledger, reg["content_groups"])
    check_file(audit / "images.jsonl", reg["audit_images"])
    original_counts = check_raw(source, audit)
    work = project / "work" / STUDY
    allocation = read(project / "reports/local" / STUDY / "allocation.json")
    selected = {}
    for role in ("train", "calibration", "final"):
        seal = work / role / "input_seal.json"
        check_file(seal, allocation["input_seal_sha256"][role])
        lock = read(seal)
        view = work / role / "view"
        check_file(view / "samples.csv", lock["manifest_sha256"])
        with (view / "samples.csv").open(newline="") as stream:
            for order, row in enumerate(csv.DictReader(stream), 1):
                sid = row["sample_id"]
                if sid in selected or row["array_file"] != f"arrays/{sid}.npy":
                    raise ValueError("Invalid split manifest")
                selected[sid] = (role, order, lock["array_sha256"][sid])
    with ledger.open(encoding="utf-8") as stream:
        groups = {r["sample_id"]: r for r in map(json.loads, stream) if r["sample_id"] in selected}
    with (audit / "images.jsonl").open(encoding="utf-8") as stream:
        records = {r["image_id"]: r for r in map(json.loads, stream)}
    table = []
    with ZipFile(out / "03-images.partial", "x", compression=ZIP_DEFLATED, compresslevel=1) as z:
        for sid, (role, order, expected) in selected.items():
            g = groups[sid]
            r = records[g["representative_image_id"]]
            if g["representative_path"] != r["image_path"] or g["pixel_sha256"] != r["pixel_sha256"]:
                raise ValueError("Representative differs from audit")
            arr = work / role / "view/arrays" / (sid + ".npy")
            check_file(arr, expected)
            raw = (source / r["image_path"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != r["file_sha256"]:
                raise ValueError("TIFF differs from audit")
            with Image.open(io.BytesIO(raw)) as image:
                pixel = np.asarray(image)
            cached = np.load(arr, allow_pickle=False)
            if pixel.dtype != np.uint16 or cached.dtype != np.uint16 or cached.ndim != 2:
                raise ValueError("Expected 16-bit monochrome")
            np.testing.assert_array_equal(pixel, cached)
            dest = f"images/receipt/{sid}"
            z.writestr(dest + ".tif", raw)
            xml_hash = r.get("xml_sha256", "")
            if bool(xml_hash) != (r["xml_status"] == "PARSED"):
                raise ValueError("XML status differs from hash availability")
            if xml_hash:
                xml = (source / r["xml_path"]).read_bytes()
                if hashlib.sha256(xml).hexdigest() != r["xml_sha256"]:
                    raise ValueError("XML differs from audit")
                z.writestr(dest + ".xml", xml)
            z.write(arr, f"images/{role}/view/arrays/{sid}.npy")
            table.append(dict(role=role, order=order, sample_id=sid, tiff_sha256=r["file_sha256"],
                              xml_sha256=xml_hash, npy_sha256=expected,
                              physical_weld="unknown", source_film="unknown"))
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
        z.writestr("images/index.csv", stream.getvalue().encode())
        z.writestr("images/README.txt", (
            "受限。请勿公开。receipt 内为原样复制的已接收裁剪 TIFF 与实际存在的 XML，文件只改外部索引名。"
            "图内标记和元数据仍可能识别来源。每种入选像素取一个审计代表。"
            "三个 view 为无损 uint16 数组。index 的空 XML 栏指没有对应 XML，和类别无关。"
            "原始母片、物理焊口号和母片到裁剪图的映射未提供。\n").encode())
    if Counter(r["role"] for r in table) != allocation["role_counts"]:
        raise ValueError("Counts differ from original allocation")
    (out / "03-images.partial").rename(out / "03-images.zip")
    summary = dict(receipt_files=original_counts, selected_tiff=len(table),
                   selected_xml=sum(bool(r["xml_sha256"]) for r in table),
                   pixel_matches=len(table), roles=allocation["role_counts"])
    (out / "audit.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("project", "source", "out"):
        cli.add_argument("--" + flag, required=True, type=lambda s: Path(s).resolve())
    os.umask(0o077)
    build(**vars(cli.parse_args()))
