"""Compare the project registry, BibTeX and manuscript. Optionally requery DOI records."""

import argparse
import json
from pathlib import Path
import re
import time
import unicodedata
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def normalize(value):
    value = unicodedata.normalize("NFKD", value.casefold())
    return re.sub(r"[^a-z0-9]", "", value)


def field_map(bib):
    """This repository keeps one braced field per line."""
    entries = {}
    for key, body in re.findall(r"^@\w+\{([^,]+),\n(.*?)^\}", bib, re.M | re.S):
        if key in entries:
            raise ValueError(f"Duplicate BibTeX key {key}")
        fields = re.findall(r"^\s*(\w+)\s*=\s*\{(.*)\},?\s*$", body, re.M)
        if len(fields) != len(dict(fields)):
            raise ValueError(f"Repeated field in {key}")
        entries[key] = dict(fields)
    return entries


def names(value):
    return [normalize(" ".join(reversed(name.split(", ")))) for name in value.split(" and ")]


def compare(actual, expected, key):
    if actual != expected:
        raise ValueError(f"{key} differs: {actual!r} vs {expected!r}")


def check_doi(row, doi, fields):
    key = row["id"]
    url = "https://api.crossref.org/works/" + doi
    request = Request(url, headers={"User-Agent": "WeldStudy-bibliographic-review/1.0"})
    with urlopen(request, timeout=40) as response:
        result = json.load(response)["message"]
    compare(result["DOI"].lower(), doi.lower(), key + " DOI")
    compare(normalize(result["title"][0]), normalize(row["title"]), key + " title")
    people = result["author"]
    expected = row["authors"].split("; ")
    compare(len(people), len(expected), key + " author count")
    for person, name in zip(people, expected):
        given, family = person["given"], person["family"]
        # L34 publisher byline is surname-first. L32 IEEE lists initials.
        if key == "L34":
            given, family = family, given
        if key == "L32":
            name = name[0] + " " + name.split()[-1]
        compare(normalize(given + family), normalize(name), key + " author")
    if key == "L32":
        compare(str(row["year"]) in result["event"]["name"], True, key + " event year")
    elif key == "L39":
        # Applied Sciences assigns this December 2021 online article to the first 2022 issue.
        compare(doi.lower(), "10.3390/app12010123", key + " article")
        compare(result["issued"]["date-parts"][0], [2021, 12, 23], key + " online date")
        compare((row["year"], result["volume"], result["issue"], result["page"]),
                (2022, "12", "1", "123"), key + " issue citation")
    else:
        compare(result["issued"]["date-parts"][0][0], row["year"], key + " year")
    if "journal" in fields:
        compare(normalize(result["container-title"][0]), normalize(fields["journal"]), key + " journal")
    for field, item in [("volume", "volume"), ("issue", "number"), ("page", "pages")]:
        if field in result and item in fields:
            expected_value = result[field]
            if field == "page" and key == "L27":
                compare(expected_value, "3023-3032", key + " IEEE pages")
                expected_value = "3024-3033"  # CVF conference proceedings
            compare(normalize(fields[item]), normalize(expected_value), key + " " + field)
    time.sleep(0.4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crossref", action="store_true", help="also compare current DOI metadata online")
    parser.add_argument("--compiled", action="store_true", help="also compare a local BibTeX build")
    args = parser.parse_args()
    registry = json.loads((ROOT / "docs/literature.json").read_text(encoding="utf8"))
    bib = (ROOT / "paper/references.bib").read_text(encoding="utf8")
    tex = (ROOT / "paper/main.tex").read_text(encoding="utf8")
    entries = field_map(bib)
    for field in ("key", "id", "identifier", "title"):
        compare(len({normalize(r[field]) for r in registry}), len(registry), "unique " + field)
    compare(set(entries), {r["key"] for r in registry}, "BibTeX keys")
    compare(len(entries), len(re.findall(r"^@\w+\{", bib, re.M)), "parsed records")
    cited = {s.strip() for keys in re.findall(r"\\cite\{([^}]+)\}", tex) for s in keys.split(",")}
    compare(cited - set(entries), set(), "unresolved citations")
    if args.compiled:
        bbl = (ROOT / "paper/main.bbl").read_text(encoding="utf8")
        compare(set(re.findall(r"\\bibitem\{([^}]+)\}", bbl)), cited, "compiled citations")
    doi_count = 0
    for record in registry:
        key = record["id"]
        entry = entries[record["key"]]
        compare(normalize(entry["title"]), normalize(record["title"]), key + " title")
        compare(names(entry["author"]), list(map(normalize, record["authors"].split("; "))), key + " authors")
        compare(int(entry["year"]), record["year"], key + " year")
        identifier = record["identifier"].split(";")[0]
        if identifier.startswith("10."):
            compare(entry["doi"], identifier, key + " DOI")
            doi_count += 1
            if args.crossref:
                check_doi(record, identifier, entry)
        if identifier.startswith("arXiv:"):
            compare(entry["eprint"], identifier.split(":")[1], key + " preprint")
        for field in ("pages", "volume"):
            if field in entry:
                compare(normalize(entry[field]) in normalize(record["venue"]), True, key + " " + field)
    print(f"Matched {len(registry)} records, {doi_count} DOI keys, {len(cited)} cited keys.")
    if args.crossref:
        print(f"Rechecked {doi_count} DOI records against Crossref.")


if __name__ == "__main__":
    main()
