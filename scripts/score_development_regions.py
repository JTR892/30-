"""Seal two independent appearance ratings before joining them to the region identities."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from weldstudy.xml_audit import sha256_file


READERS = ("a", "b")
VIEWS = ("whole", "roi", "context")
CONTRASTS = (("roi", "context"), ("roi", "whole"), ("context", "whole"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def now():
    return datetime.now(timezone.utc).isoformat()


def observations(path, reader, pages):
    record = read(path)
    if record["reader"] != reader:
        raise ValueError("Submission carries another reader's ID")
    rows = {}
    for row in record["pages"]:
        name, score = row["page"], row["score"]
        if name in rows or (score is not None and (type(score) is not int or score not in (0, 1, 2))):
            raise ValueError("Duplicate page or invalid ordinal score")
        if not isinstance(row["note"], str) or not row["note"].strip():
            raise ValueError("Every pair needs a concrete observation")
        if row["class_text"] is not None and (not isinstance(row["class_text"], str) or not row["class_text"].strip()):
            raise ValueError("Legible class text must be transcribed")
        rows[name] = row
    if rows.keys() != pages:
        raise ValueError("Each reader must submit every published blind page once")
    return rows


def binding(folder, plan_path, rubric):
    freeze_path = folder / "private/packet_freeze.json"
    freeze = read(freeze_path)
    hashes = {p.name: sha256_file(p) for p in (folder / "blinded").iterdir()}
    plan = read(plan_path)
    if (plan["study_id"] != freeze["study_id"] or freeze["plan_sha256"] != sha256_file(plan_path)
            or not hashes or hashes != freeze["page_sha256"]):
        raise ValueError("Submitted packet does not match its registered plan and freeze")
    if sha256_file(rubric) != sha256_file(folder / "ratings/READING_FORM.txt"):
        raise ValueError("Reader instructions differ from the public rubric")
    pages = {Path(name).stem for name in hashes}
    records, submissions = {}, {}
    for reader in READERS:
        path = folder / "ratings" / f"reader_{reader}.json"
        records[reader] = observations(path, reader, pages)
        submissions[reader] = sha256_file(path)
    return {"study_id": plan["study_id"], "plan_sha256": sha256_file(plan_path),
            "packet_freeze_sha256": sha256_file(freeze_path), "regions_sha256": freeze["regions_sha256"],
            "rubric_sha256": sha256_file(rubric), "submissions": submissions}, records


def ordinal_counts(values):
    counts = Counter(values)
    return {"available": len(values), "assessable": len(values) - counts[None],
            "similar": counts[2], "partial": counts[1], "different": counts[0], "unassessable": counts[None]}


def paired_difference(values):
    counts = Counter()
    for left, right in values:
        if left is None or right is None:
            counts["missing_score"] += 1
        elif left > right:
            counts["higher"] += 1
        elif left < right:
            counts["lower"] += 1
        else:
            counts["equal"] += 1
    return {k: counts[k] for k in ("higher", "equal", "lower", "missing_score")}


def summarize(pages, records):
    by_pair, categories = {}, {}
    for name, row in pages.items():
        pid, view = row["parent_page"], row["view"]
        fields = by_pair.setdefault(pid, {})
        tags = (tuple(row["class_pair"]), row["stratum"])
        if view not in VIEWS or view in fields or categories.setdefault(pid, tags) != tags:
            raise ValueError("Region key has duplicate fields or inconsistent parent metadata")
        fields[view] = name
    if any("whole" not in fields for fields in by_pair.values()):
        raise ValueError("Whole view missing from parent pairs")
    strata = {s for _, s in categories.values()}
    classes = {c for c, _ in categories.values()}
    groups = {"all": list(by_pair)}
    groups.update({s: [p for p, (_, t) in categories.items() if t == s] for s in sorted(strata)})
    groups.update({" / ".join(c): [p for p, (t, _) in categories.items() if t == c] for c in sorted(classes)})
    report = {}
    for key, parents in groups.items():
        complete = [p for p in parents if set(by_pair[p]) == set(VIEWS)]
        data = {"parent_pairs": len(parents), "all_three_available": len(complete), "views": {}, "contrasts": {}}
        for view in VIEWS:
            pages_for_view = [by_pair[p][view] for p in parents if view in by_pair[p]]
            columns = [[records[r][n]["score"] for n in pages_for_view] for r in READERS]
            assessable = [(a,b) for a,b in zip(*columns) if a is not None and b is not None]
            data["views"][view] = {
                **{r: ordinal_counts(v) for r,v in zip(READERS, columns)},
                "agreement": {"both_assessable": len(assessable), "exact_assessable": sum(a==b for a,b in assessable),
                              "exact_including_unassessable": sum(a==b for a,b in zip(*columns))}}
        for left, right in CONTRASTS:
            data["contrasts"][f"{left}_minus_{right}"] = {
                r: paired_difference([(records[r][by_pair[p][left]]["score"], records[r][by_pair[p][right]]["score"])
                                      for p in complete]) for r in READERS}
        report[key] = data
    return {"groups": report, "class_text_flagged_pages": {
        r: sum(o["class_text"] is not None for o in records[r].values()) for r in READERS}}


def main(action, folder, plan_path, rubric):
    bound, records = binding(folder, plan_path, rubric)
    lock_path = folder / "ratings_lock.json"
    if action == "lock":
        write_new(lock_path, {**bound, "locked_utc": now()})
        return
    lock = read(lock_path)
    key_path = folder / "private/regions.json"
    if any(lock[k] != v for k, v in bound.items()) or sha256_file(key_path) != bound["regions_sha256"]:
        raise ValueError("Packet, submissions or region map changed after lock")
    pages = read(key_path)["pages"]
    if set(pages) != records["a"].keys():
        raise ValueError("Blind packet differs from key pages")
    result = summarize(pages, records)
    write_new(folder / "reader_results.json", {**result, "lock_sha256": sha256_file(lock_path), "scored_utc": now()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("lock", "score"))
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--plan-path", type=Path, required=True)
    parser.add_argument("--rubric", type=Path, required=True)
    main(**vars(parser.parse_args()))
