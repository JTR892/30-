"""Inventory source-related fields in a received TIFF/XML snapshot without decoding pixels."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from PIL import Image


UID_TAGS = {"study": "0020,000d", "series": "0020,000e", "instance": "0008,0018"}


def json_lines(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def xml_fields(element):
    paths = set()

    def visit(node, path):
        paths.add(path)
        paths.update(f"{path}/@{key}" for key in node.attrib)
        for child in node:
            visit(child, f"{path}/{child.tag}")

    visit(element, element.tag)
    return paths


def embedded_fields(packet):
    try:
        element = ET.fromstring(packet)
    except ET.ParseError:
        return "unparsed", {}
    if element.tag != "data-set":
        return "other_xml", {}
    # Direct fields belong to this object. Nested sequences may describe other objects.
    values = {node.attrib["tag"].lower(): (node.text or "").strip()
              for node in element.findall("element")}
    return "data-set", values


def summarize_links(screening, survey, tagged_contents):
    groups = list(json_lines(screening / "private_reference" / "content_groups.jsonl"))
    pixels = {g["representative_image_id"]: g["pixel_sha256"] for g in groups}
    eligible = {g["pixel_sha256"]: g["eligible_candidate"] for g in groups}
    coverage = Counter()
    mixed_coverage = Counter()
    for pair in json_lines(survey / "similarity_queue.jsonl"):
        first = pixels[pair["first_image_id"]]
        second = pixels[pair["second_image_id"]]
        covered = sum(p in tagged_contents for p in (first, second))
        coverage[covered] += 1
        if eligible[first] != eligible[second]:
            mixed_coverage[covered] += 1
    return {
        "distinct_contents_with_dataset": len(tagged_contents),
        "candidate_contents_with_dataset": sum(eligible[p] for p in tagged_contents),
        "held_contents_with_dataset": sum(not eligible[p] for p in tagged_contents),
        "similarity_pairs_by_covered_endpoints": {n: coverage[n] for n in (0, 1, 2)},
        "candidate_held_pairs_by_covered_endpoints": {n: mixed_coverage[n] for n in (0, 1, 2)},
    }


def inventory(audit, screening, survey):
    root = Path(json.loads((audit / "summary.json").read_text())["dataset_root"])
    snapshot = json.loads((audit / "input_snapshot.json").read_text())
    files = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if files != snapshot.keys():
        raise ValueError("Receipt membership differs from the audit snapshot")

    file_types = Counter()
    tag_files = Counter()
    text_values = defaultdict(set)
    field_files = Counter()
    database_values = Counter()
    xml_digests = {r["xml_path"]: r["xml_sha256"] for r in json_lines(audit / "xml_records.jsonl")}
    pixels = {r["image_path"]: r["pixel_sha256"] for r in json_lines(audit / "images.jsonl")}
    if set(xml_digests) != {name for name in files if Path(name).suffix.lower() == ".xml"}:
        raise ValueError("XML records differ from the receipt inventory")
    packet_types = Counter()
    counts = {name: Counter() for name in UID_TAGS}
    contents = {name: defaultdict(set) for name in UID_TAGS}
    tagged = set()
    drive_counts = Counter()

    for name in sorted(files):
        path = root / name
        stat = path.stat()
        if [stat.st_size, stat.st_mtime_ns] != snapshot[name]:
            raise ValueError("Receipt file changed since the audit")
        kind = path.suffix.lower()
        if path.name == ".DS_Store":
            kind = "Finder index"
        file_types[kind] += 1
        if kind in {".tif", ".tiff"}:
            with Image.open(path) as image:
                tags = image.tag_v2
                tag_files.update(tags.keys())
                for key in tags:
                    if tags.tagtype[key] == 2:  # TIFF ASCII
                        text_values[key].add(str(tags[key]))
                if 700 in tags:
                    packet_type, fields = embedded_fields(tags[700])
                    packet_types[packet_type] += 1
                    if packet_type == "data-set":
                        tagged.add(pixels[name])
                        for level, code in UID_TAGS.items():
                            value = fields.get(code)
                            if value:
                                counts[level][value] += 1
                                contents[level][value].add(pixels[name])
                        description = fields.get("3002,0004", "")
                        drive_counts[len(re.findall(r"[A-Za-z]:[\\/]", description))] += 1
        elif kind == ".xml":
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != xml_digests[name]:
                raise ValueError("XML content differs from the audited record")
            element = ET.fromstring(raw)
            field_files.update(xml_fields(element))
            value = element.findtext("source/database")
            if value is None:
                database_values["absent"] += 1
            elif value.strip().casefold() == "unknown":
                database_values["unknown"] += 1
            elif value.strip():
                database_values["other text"] += 1
            else:
                database_values["empty"] += 1
    return {
        "files_by_type": file_types,
        "tiff_first_ifd_files_by_tag": tag_files,
        "tiff_first_ifd_distinct_ascii_values": {k: len(v) for k, v in text_values.items()},
        "xml_files_by_field": field_files,
        "xml_source_database": database_values,
        "tag_700_packet_types": packet_types,
        "embedded_uid_levels": {
            level: {
                "files_with_value": sum(freq.values()),
                "distinct_values": len(freq),
                "values_in_multiple_files": sum(n > 1 for n in freq.values()),
                "values_with_multiple_contents": sum(len(members) > 1 for members in contents[level].values()),
            } for level, freq in counts.items()
        },
        "rt_description_files_by_drive_prefix_count": drive_counts,
        **summarize_links(screening, survey, tagged),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--screening", type=Path, required=True)
    parser.add_argument("--survey", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = inventory(args.audit, args.screening, args.survey)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, ensure_ascii=False)
        stream.write("\n")
