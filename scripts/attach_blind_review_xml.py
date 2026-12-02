"""After both blind reading locks, attach audited source boxes to the private pair mapping."""
import argparse
from datetime import datetime
import json
from pathlib import Path

from scripts.prepare_development_blind_review import read, timestamp
from weldstudy.xml_audit import envelope_valid, parse_xml, sha256_file


def verify_lock(plan_path, evidence):
    folder = evidence / "private"
    lock_path = evidence / "ratings_lock.json"
    lock, packet = read(lock_path), read(folder/"packet_freeze.json")
    if (lock["study_id"] != packet["study_id"]
            or lock["plan_sha256"] != packet["plan_sha256"] or sha256_file(plan_path) != packet["plan_sha256"]
            or datetime.fromisoformat(lock["locked_utc"]) < datetime.fromisoformat(packet["frozen_utc"])
            or lock["packet_sha256"] != packet["page_sha256"]):
        raise ValueError("Reader lock and packet versions differ")
    actual = {p.name:sha256_file(p) for p in (evidence/"blinded").glob("*.png")}
    if actual != packet["page_sha256"] or sha256_file(folder/"selection.json") != packet["selection_sha256"]:
        raise ValueError("Blind packet or private mapping changed")
    if set(lock["ratings_sha256"]) != {"reader_a.json","reader_b.json"} or any(
            sha256_file(evidence/"ratings"/name) != digest for name,digest in lock["ratings_sha256"].items()):
        raise ValueError("Both completed reader files must match the locked versions")
    return {"ratings_lock_sha256":sha256_file(lock_path), "packet_freeze_sha256":sha256_file(folder/"packet_freeze.json")}


def attach(plan_path, evidence, audit):
    target = evidence/"private/key.json"
    if target.exists():
        raise FileExistsError(target)
    proof = verify_lock(plan_path, evidence)
    key = read(evidence/"private/selection.json")
    selected = {side["sample_id"]:side for page in key["pages"].values() for side in (page["A"],page["B"])}
    members = {i for side in selected.values() for i in side["member_image_ids"]}
    opened = timestamp()
    root = Path(read(audit/"summary.json")["dataset_root"])
    with (audit/"images.jsonl").open(encoding="utf-8") as stream:
        lookup = {r["image_id"]:r for r in map(json.loads,stream) if r["image_id"] in members}
    if lookup.keys() != members:
        raise ValueError("Selected member missing from the private audit")
    all_sources = {}
    for sid, side in selected.items():
        sources = []
        expected = None
        for member in side["member_image_ids"]:
            item = lookup[member]
            path = root/item["xml_path"]
            xml = parse_xml(path)
            w, h = side["width"],side["height"]
            if (xml["parse_status"] != "PARSED" or xml["xml_sha256"] != item["xml_sha256"]
                    or [xml["width"],xml["height"],item["width"],item["height"]] != [w,h,w,h]):
                raise ValueError("Original XML version or dimensions differ from its development image")
            boxes = sorted(obj["box"] for obj in xml["objects"] if obj["name"] == side["label"])
            if not boxes or not all(envelope_valid(b,w,h) for b in boxes):
                raise ValueError("Missing or structurally invalid target reference boxes")
            if expected is None:
                expected = boxes
            elif boxes != expected:
                raise ValueError("Duplicate members carry different target reference coordinates")
            sources.append({"member_id":member, "xml_sha256":xml["xml_sha256"], "xml_path":item["xml_path"]})
        all_sources[sid] = {"boxes":expected, "xml_sources":sources}
    for page in key["pages"].values():
        for side in (page["A"],page["B"]):
            side.update(all_sources[side["sample_id"]])
    key.update({**proof, "xml_opened_utc":opened, "attached_utc":timestamp(),
                "selected_member_records":len(members), "unique_xml_files_verified":len(
                    {record["xml_path"] for source in all_sources.values() for record in source["xml_sources"]}),
                "coordinate_rule":"unmodified source xmin,ymin,xmax,ymax; compare x*width,y*height inclusively"})
    with target.open("x",encoding="utf-8") as stream:
        json.dump(key,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write("\n")
    print(f"Attached verified source geometry to {len(key['pages'])} frozen pairs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("plan-path","evidence","audit"):
        parser.add_argument("--"+flag,type=Path,required=True)
    attach(**vars(parser.parse_args()))
