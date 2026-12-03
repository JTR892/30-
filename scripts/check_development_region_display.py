"""Post-hoc display check of the sealed FC-P07 pages, once both readings are locked."""

import argparse
import json
from pathlib import Path
from statistics import median

from PIL import Image

from weldstudy.xml_audit import sha256_file


def limits(values):
    if not values:
        return None
    return {"minimum": min(values), "median": median(values), "maximum": max(values)}


def check(evidence):
    freeze_path = evidence / "private/packet_freeze.json"
    freeze = json.loads(freeze_path.read_text())
    lock = json.loads((evidence / "ratings_lock.json").read_text())
    source = evidence / "private/regions.json"
    if lock["packet_freeze_sha256"] != sha256_file(freeze_path) or freeze["regions_sha256"] != sha256_file(source):
        raise ValueError("Display check requires the locked region packet")
    key = json.loads(source.read_text())
    ranges = {"roi": {}, "context": {}}
    for name, page in key["pages"].items():
        view = page["view"]
        if view not in ranges:
            continue
        path = evidence / "blinded" / (name + ".png")
        if sha256_file(path) != freeze["page_sha256"][path.name]:
            raise ValueError("Rendered pixels differ from the blind packet")
        with Image.open(path) as image:
            for side in ("A", "B"):
                x, y, w, h = page["field_xywh"][side][0]
                lo, hi = image.crop((x, y, x + w, y + h)).getextrema()
                sample = page[side]
                if ranges[view].setdefault(sample, hi - lo) != hi - lo:
                    raise ValueError("A repeated field has different displayed extrema")
    short_sides, area_percent = [], []
    for image in key["images"].values():
        if image["roi"] is not None:
            left, top, right, bottom = image["roi"]
            short_sides.append(min(right - left, bottom - top))
            area_percent.append(100 * (right - left) * (bottom - top) / (image["width"] * image["height"]))
    return {"native_short_side_pixels": limits(short_sides), "area_percent": limits(area_percent),
            "fields_under_one_percent": sum(v < 1 for v in area_percent),
            "display_range_8bit": {view: {"distinct_displayed_fields": len(rows),
                                         "range": limits(list(rows.values())), "constant": sum(v == 0 for v in rows.values())}
                                   for view, rows in ranges.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    print(json.dumps(check(parser.parse_args().evidence), ensure_ascii=False, indent=2))
