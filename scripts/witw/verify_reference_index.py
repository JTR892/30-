"""Reconcile the December reference index with the registry, sources and rendered PDFs."""
import csv
import json
import re

from pypdf import PdfReader

from scripts.verify_literature import ROOT, citation_keys, compare, field_map, normalize

PAPER = ROOT / "paper"
INDEX = ROOT / "docs/witw_20261219/reference-index.csv"


def positions(stem):
    """The four documents in this edition put each citation command on one line."""
    tex = (PAPER / (stem + ".tex")).read_text(encoding="utf8")
    lines, sections = {}, {}
    section = sub = 0
    for number, line in enumerate(tex.splitlines(), 1):
        if line.startswith(r"\section{"):
            section, sub = section + 1, 0
        if line.startswith(r"\subsection{"):
            sub += 1
        for key in citation_keys(line):
            lines.setdefault(key, []).append(str(number))
            sections.setdefault(key, []).append(f"{section}.{sub}" if sub else str(section))
    compare(list(lines), citation_keys(tex), stem + " reference positions")
    return lines, sections


def verify_pages(rows, selected):
    guide = PdfReader(PAPER / "reference-guide.pdf")
    compare(len(guide.pages), 11, "guide pages")
    seen = []
    for page in guide.pages[1:]:
        text = re.sub(r"\s", "", page.extract_text())
        links = []
        for ref in page["/Annots"]:
            action = ref.get_object().get("/A")
            if action and action.get_object()["/S"] == "/URI":
                links.append(action.get_object()["/URI"])
        page_ids = []
        for row in rows:
            if row["record"] in links:
                for expected in (row["id"], row["original_title"] or row["title"], row["role"]):
                    compare(re.sub(r"\s", "", expected) in text, True, row["id"] + " guide")
                page_ids.append(row["id"])
        compare(len(set(links)), len(page_ids), "guide link count")
        seen.extend(page_ids)
    compare(sorted(seen), sorted(r["id"] for r in rows), "guide publications")
    for stem in ("witw", "witw-zh"):
        pdf = PdfReader(PAPER / (stem + ".pdf"))
        text = "\n".join(p.extract_text() for p in pdf.pages[14:])
        refs = re.split(r"^\[\d+\]", text, flags=re.M)[1:]
        compare(len(refs), len(selected), stem + " reference count")
        for row, entry in zip(selected, refs, strict=True):
            tag = stem + " [" + row["witw"] + "]"
            compare(normalize(row["title"]) in normalize(entry), True, tag + " title")
            if row["doi"]:
                compare(row["record"] in entry, True, tag + " full DOI link")


def main():
    with INDEX.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    docs = {n: positions(n) for n in ("main", "boundary", "witw", "witw-zh")}
    reg = json.loads((ROOT / "docs/literature.json").read_text(encoding="utf8"))
    bib = field_map((PAPER / "references.bib").read_text(encoding="utf8"))
    compare([r["id"] for r in rows], [r["id"] for r in reg], "registry order")
    for row, rec in zip(rows, reg, strict=True):
        key = row["key"]
        for f in ("key", "title", "authors", "year", "venue"):
            compare(row[f], str(rec[f]), key + " " + f)
        compare(row["original_title"], rec.get("original_language", {}).get("title", ""), key)
        doi = bib[key].get("doi", "")
        compare(row["doi"], doi, key + " DOI")
        record = "https://doi.org/" + doi if doi else bib[key]["url"]
        compare(row["record"], record, key + " link")
        review = rec.get("edition_review", rec["bibliographic_check"])
        compare(row["november_item"], str(review.get("november_list_position", "")), key)
        compare(int(row["november_links"]), len(review.get("november_links", [])), key)
        for stem, col in zip(docs, ("main_lines", "boundary_lines", "en_lines", "zh_lines"), strict=True):
            compare(row[col], ", ".join(docs[stem][0].get(key, [])), key + " " + col)
        compare(row["section"], ", ".join(docs["witw"][1].get(key, [])), key + " sections")
    selected = sorted((r for r in rows if r["witw"]), key=lambda r: int(r["witw"]))
    compare([int(r["witw"]) for r in selected], list(range(1, len(selected) + 1)), "numbering")
    for stem in ("witw", "witw-zh"):
        compare([r["key"] for r in selected], list(docs[stem][0]), stem + " key order")
    for field, n in (("previous_witw", 14), ("november_item", 19), ("v04", 6)):
        compare(sorted(int(r[field]) for r in rows if r[field]), list(range(1, n + 1)), field)
    compare([r["id"] for r in rows if r["previous_witw"] and not r["witw"]], [], "lost citations")
    verify_pages(rows, selected)
    print(f"Matched {len(rows)} guide entries and {len(selected)} references in both languages.")


if __name__ == "__main__":
    main()
