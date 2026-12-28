"""Custodian only: check the original association graph and private eligibility records."""
import argparse
import csv
from hashlib import sha256
import io
import os
from collections import Counter
from pathlib import Path
import sys
from zipfile import ZipFile

from research_supplement.data.receipt import PARENT, ROOT, check_file, read
from research_supplement.evaluation.export import Packet, ROLES, csv_bytes
from research_supplement.evaluation.replay import checksum_folder, require, rows, split_replay


def export(project, out):
    if out.is_relative_to(ROOT) or out.is_relative_to(project):
        raise ValueError("Keep the identifying ledger outside Git")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    logs = project/"reports/local"
    audit = project/"reports/audit/2026-11-29-v2"
    vault = project/"reports/audit/2026-11-29-screening-v1/private_reference"
    registration = read(logs/PARENT/"registration.json")["inputs_sha256"]
    pack = Packet(out/"05-lineage.zip","lineage")
    for name, path in [
        ("content_groups",vault/"content_groups.jsonl"),
        ("audit_images",audit/"images.jsonl"),
        ("source_evidence",logs/"source-groups-20261201-r1/catalog-r2/source_evidence.private.jsonl"),
        ("pair_evidence",logs/"w1-w2-20261130/source-v1/pair_evidence.jsonl"),
        ("candidate_manifest",project/"work/masked-pool/2026-11-29-v1/samples.csv"),
    ]:
        pack.put(name+path.suffix,path,registration[name])
    pack.put("xml_records.jsonl",audit/"xml_records.jsonl")
    pack.put("xml-settings.json",logs/"xml-audit-config-20261129.json")
    pack.put("README.txt", "仅限数据保管人。含原始标识和来源记录，禁止公开。未包含匿名编号密钥或物理母片映射。\n".encode())
    pack.finish()


def verify_receipt(ledger, packet, ref, intake, images):
    """Connect the original cropped files to the representative copies and the allocation."""
    from weldstudy.source_survey import read_jsonl
    audits = read_jsonl(ledger/"audit_images.jsonl")
    original = {r["image_path"]:r["file_sha256"] for r in audits}
    xml = read_jsonl(ledger/"xml_records.jsonl")
    original.update({r["xml_path"]:r["xml_sha256"] for r in xml})
    require(len(original)==len(audits)+len(xml)==32932+13859, "Receipt path inventory differs")
    if intake:
        seen = set()
        with ZipFile(intake) as z:
            for record in z.infolist():
                path = Path(record.filename)
                if record.is_dir() or path.parts[0]=="__MACOSX" or path.name.startswith("._"):
                    continue
                if path.suffix.lower() not in {".tif",".tiff",".xml"}:
                    continue
                # The original ZIP contains one top-level receipt directory.
                rel = Path(*path.parts[1:]).as_posix()
                require(rel in original and rel not in seen, "Unexpected or repeated receipt path")
                require(sha256(z.read(record)).hexdigest()==original[rel],"Receipt bytes differ")
                seen.add(rel)
        require(seen==original.keys(), "Incomplete receipt ZIP")
        print(len(audits),"original cropped TIFF and",len(xml),"XML payloads match the intake ledger")
    if images:
        by_id = {r["image_id"]:r for r in audits}
        with ZipFile(images) as z:
            index = list(csv.DictReader(io.StringIO(z.read("images/index.csv").decode())))
        split = rows(packet/"configs/split.csv")
        require(len(index)==len(split), "Incomplete image index")
        for entry, selected in zip(index,split):
            require(all(entry[k]==selected[k] for k in ("sample_id","order","role",
                                                         "physical_weld","source_film")), "Image link differs")
            group = ref[entry["sample_id"]]
            item = by_id[group["representative_image_id"]]
            require(group["representative_path"]==item["image_path"] and
                    group["pixel_sha256"]==item["pixel_sha256"] and
                    entry["tiff_sha256"]==item["file_sha256"] and
                    entry["xml_sha256"]==(item.get("xml_sha256") or ""), "Representative differs from intake")
        print(len(index),"representatives linked from image index to source and split")


def trace_crops(split, ref, evidence, audits):
    """Join every received copy to its selected representative. No inferred film IDs."""
    by_id = {r["image_id"]: r for r in audits}
    source = {r["representative_image_id"]: r for r in evidence}
    require(len(by_id) == len(audits) and len(source) == len(evidence) == len(ref),
            "Duplicate or missing receipt identity")
    require(all(r["physical_source_id"] is None and r["source_group_status"] == "UNVERIFIED"
                for r in evidence), "Physical source status differs from the archived survey")
    members = [i for group in ref.values() for i in group["member_image_ids"]]
    require(set(members) == by_id.keys() and len(members) == len(by_id), "Receipt membership differs")
    links = []
    for r in split:
        g = ref[r["sample_id"]]
        rep = g["representative_image_id"]
        s = source[rep]
        require(rep in g["member_image_ids"] and
                sorted(g["member_image_ids"]) == sorted(s["original_image_ids"]),
                "Recorded copies differ")
        for i in g["member_image_ids"]:
            img = by_id[i]
            require(img["pixel_sha256"] == g["pixel_sha256"], "Content link differs")
            links.append(dict(role=r["role"], order=r["order"], sample_id=r["sample_id"],
                              component=r["component"], representative=int(i == rep),
                              identical_bytes=int(img["file_sha256"] == by_id[rep]["file_sha256"]),
                              received_id=i, received_tiff=img["image_path"],
                              received_xml=img.get("xml_path") or "",
                              has_record_relation=int(bool(s["recorded_relation_ids"])),
                              source_group_status=s["source_group_status"],
                              physical_weld=r["physical_weld"], source_film=r["source_film"]))
    totals = []
    for role in (*ROLES, "formal_total"):
        entries = [v for v in links if v["role"] == role or role == "formal_total"]
        reps = [v for v in entries if v["representative"]]
        totals.append(dict(role=role, received_tiffs=len(entries), selected_contents=len(reps),
                           extra_identical_files=sum(v["identical_bytes"] for v in entries)-len(reps),
                           representative_xml=sum(bool(v["received_xml"]) for v in reps),
                           with_record_relation=sum(v["has_record_relation"] for v in reps),
                           physical_source_unverified=sum(v["source_group_status"] == "UNVERIFIED"
                                                          for v in reps)))
    return totals, links


def verify(packet, ledger, intake=None, images=None, trace_out=None):
    sys.path.insert(0,str(ROOT/"src"))
    from scripts.prepare_receipt_holdout import allocate
    from weldstudy.source_survey import read_jsonl
    checksum_folder(ledger)
    checksum_folder(packet)
    split_replay(packet)
    locks = read(packet/"configs/registration.json")["inputs_sha256"]
    for stem in ("content_groups","audit_images","source_evidence","pair_evidence","candidate_manifest"):
        ext = ".csv" if stem=="candidate_manifest" else ".jsonl"
        check_file(ledger/(stem+ext),locks[stem])
    check_file(ROOT/"config/selection_policy.v0.6.draft.json",locks["policy"])
    design = read(ROOT/"config/receipt_holdout.v1.json")
    history = {r["sample_id"] for name in ("pilot","scale")
               for r in rows(packet/f"configs/history-{name}.csv")}
    groups = read_jsonl(ledger/"content_groups.jsonl")
    counts = Counter((r["eligible_candidate"],r["xml_variant_difference"]) for r in groups)
    require(counts[True,True]==148 and counts[True,False]==27157, "Strict pool differs")
    evidence = read_jsonl(ledger/"source_evidence.jsonl")
    holdout, components, edges = allocate(groups, evidence,
        read_jsonl(ledger/"pair_evidence.jsonl"), history, design["allocation_seed"], design["target_count"])
    require(holdout == [r["sample_id"] for r in rows(packet/"configs/old-holdout.csv")],
            "Old evaluation differs")
    def indexed(records):
        return {r["anchor"]:r for r in records}
    require(indexed(components)==indexed(read_jsonl(packet/"configs/components.jsonl")),
            "Known graph membership differs")
    ref = {r["sample_id"]:r for r in groups}
    for row in rows(packet/"scoring/references.csv"):
        old = ref[row["sample_id"]]
        require(old["reference_label"]==row["reference_label"] and old["eligible_candidate"]
                and not old["xml_variant_difference"],"Label or eligibility differs")
    print(len(groups),"content nodes,",edges,"edges,",len(components),"components")
    print("Verified 27157 strict candidates, 2049 former holdouts, 7361 original reference joins")
    if intake or images:
        verify_receipt(ledger, packet, ref, intake, images)
    counts, links = trace_crops(rows(packet/"configs/split.csv"), ref, evidence,
                                read_jsonl(ledger/"audit_images.jsonl"))
    require(csv_bytes(counts) == (ROOT/"research_supplement/data/lineage_counts.csv").read_bytes(),
            "Original receipt and public lineage counts differ")
    print(len(links), "received file links; no physical source IDs in", len(evidence), "source records")
    if trace_out:
        path = trace_out.resolve()
        require(not any(path.is_relative_to(p) for p in (ROOT, ledger, packet)),
                "Keep identifying records outside Git and the original evidence")
        with path.open("xb") as f:
            f.write(csv_bytes(links))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("export","verify"))
    cli.add_argument("source",type=lambda x: Path(x).resolve())
    cli.add_argument("destination",type=lambda x: Path(x).resolve())
    cli.add_argument("--intake-zip",type=Path,help="Original received ZIP with one top-level folder")
    cli.add_argument("--images",type=Path,help="Check the 03-images.zip index against the original ledger")
    cli.add_argument("--trace-out",type=Path,help="New custodian-only CSV of original crop links")
    a = cli.parse_args()
    os.umask(0o077)
    if a.operation=="export":
        if a.images or a.intake_zip or a.trace_out:
            cli.error("Receipt comparisons apply only to verify")
        export(a.source,a.destination)
    else:
        verify(a.source,a.destination,a.intake_zip,a.images,a.trace_out)
