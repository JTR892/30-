"""Lock independent observations, then summarize them against the registered pair and XML key."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal
import json
from math import isfinite
from pathlib import Path

from weldstudy.xml_audit import sha256_file


READERS = ("reader_a", "reader_b")
SIDES = ("A", "B")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_new(path, record):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def check_reading(data, reader, expected, plan):
    pages = {row["page"]: row for row in data["pages"]}
    if data["reader"] != reader or set(pages) != expected or len(pages) != len(data["pages"]):
        raise ValueError("Each reader must submit every blind page exactly once")
    for row in pages.values():
        value = row["similarity"]
        if ((value is not None and (type(value) is not int or value not in (0, 1, 2)))
                or not row["pair_note"].strip()):
            raise ValueError("Invalid pair observation")
        for side in SIDES:
            record = row[side]
            if (any(record[k] not in plan[k] for k in ("morphology", "visibility", "limitation"))
                    or not record["note"].strip()):
                raise ValueError("Invalid side observation")
            point = record["point"]
            if point is not None and (not isinstance(point, list) or len(point) != 2 or
                                      not all(type(x) in (int, float) and isfinite(x) and 0 <= x <= 1 for x in point)):
                raise ValueError("Point coordinates must be fractions of the full field")
            text = record["embedded_class_text"]
            if text is not None and (not isinstance(text, str) or not text.strip()):
                raise ValueError("Embedded class text must be transcribed or omitted")
    return pages


def bindings(plan_path, evidence):
    plan = read(plan_path)
    freeze = read(evidence / "private/packet_freeze.json")
    plan_digest = sha256_file(plan_path)
    packet = {p.name: sha256_file(p) for p in sorted((evidence / "blinded").iterdir())}
    if (plan["study_id"] != freeze["study_id"] or freeze["plan_sha256"] != plan_digest
            or packet != freeze["page_sha256"] or not packet):
        raise ValueError("Packet or plan differs from the blind freeze")
    names = {Path(name).stem for name in packet}
    digests, readings = {}, {}
    for reader in READERS:
        path = evidence / "ratings" / (reader + ".json")
        digests[path.name] = sha256_file(path)
        readings[reader] = check_reading(read(path), reader, names, plan)
    return {"study_id": plan["study_id"], "plan_sha256": plan_digest, "packet_sha256": packet,
            "ratings_sha256": digests}, readings


def point_inside(point, image):
    if point is None:
        return None
    x = Decimal(str(point[0])) * image["width"]
    y = Decimal(str(point[1])) * image["height"]
    for box in image["boxes"]:
        left, top, right, bottom = (Decimal(str(v)) for v in box)
        if left <= x <= right and top <= y <= bottom:
            return True
    return False


def summarize(key, readings):
    pages = key["pages"]
    members, votes = Counter(), defaultdict(list)
    appearance, by_pair, morphology, quality, visibility = {}, {}, {}, {}, {}
    hits, hits_by_class, agreement = {}, {}, Counter()
    compromised, details = [], []
    for name, page in pages.items():
        group, pair = page["stratum"], " / ".join(page["class_pair"])
        votes[group].append(page["votes"])
        members.update(page[k]["sample_id"] for k in SIDES)
        values = [readings[r][name]["similarity"] for r in READERS]
        agreement["pages"] += 1
        agreement["exact_including_unassessable"] += values[0] == values[1]
        if None not in values:
            agreement["both_assessable"] += 1
            agreement["exact_among_both_assessable"] += values[0] == values[1]
        for reader in READERS:
            row = readings[reader][name]
            score = "unassessable" if row["similarity"] is None else str(row["similarity"])
            appearance.setdefault(reader, {}).setdefault(group, Counter())[score] += 1
            by_pair.setdefault(pair, {}).setdefault(reader, {}).setdefault(group, Counter())[score] += 1
            for side in SIDES:
                observed, image = row[side], page[side]
                if observed["embedded_class_text"]:
                    compromised.append({"reader": reader, "page": name, "side": side})
                inside = point_inside(observed["point"], image)
                status = "unlocalized" if inside is None else "hit" if inside else "miss"
                hits.setdefault(reader, Counter())[status] += 1
                hits_by_class.setdefault(reader, {}).setdefault(image["label"], Counter())[status] += 1
                morphology.setdefault(reader, {}).setdefault(image["label"], Counter())[observed["morphology"]] += 1
                quality.setdefault(reader, Counter())[observed["limitation"]] += 1
                visibility.setdefault(reader, Counter())[observed["visibility"]] += 1
                details.append({"reader": reader, "page": name, "side": side, "point_status": status})
    return {"pages": len(pages), "distinct_images": len(members), "uses_per_image": dict(Counter(members.values())),
            "vote_range": {g: [min(v), max(v)] for g,v in votes.items()},
            "stratum_counts": {g:len(v) for g,v in votes.items()},
            "candidate_counts": key["candidate_counts"], "appearance": appearance, "appearance_by_pair": by_pair,
            "agreement": dict(agreement), "point_results": hits, "point_results_by_class": hits_by_class,
            "morphology_by_class": morphology, "display_limitations": quality, "visibility": visibility,
            "compromised_appearances": compromised, "private_point_checks": details}


def main(action, plan_path, evidence):
    bound, readings = bindings(plan_path, evidence)
    lock_path = evidence / "ratings_lock.json"
    if action == "lock":
        save_new(lock_path, {**bound, "locked_utc": datetime.now(timezone.utc).isoformat()})
        return
    lock = read(lock_path)
    if any(lock[k] != value for k, value in bound.items()):
        raise ValueError("Reader submissions or packet changed after the blind lock")
    key_path = evidence / "private/key.json"
    key = read(key_path)
    freeze = read(evidence / "private/packet_freeze.json")
    if (freeze["frozen_utc"] >= lock["locked_utc"] or key["ratings_lock_sha256"] != sha256_file(lock_path)
            or key["xml_opened_utc"] <= lock["locked_utc"]
            or set(key["pages"]) != set(readings[READERS[0]])):
        raise ValueError("XML comparison must use the complete packet after both observations are locked")
    result = summarize(key, readings)
    save_new(evidence / "results.json", {**result, "scored_utc": datetime.now(timezone.utc).isoformat(),
                                         "ratings_lock_sha256": sha256_file(lock_path), "key_sha256": sha256_file(key_path)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("lock", "score"))
    parser.add_argument("--plan-path", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    main(args.action, args.plan_path, args.evidence)
