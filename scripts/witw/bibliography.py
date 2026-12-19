"""Build the two language editions' shared reference list and importable BibTeX."""
import re

from scripts.verify_literature import ROOT, citation_keys, compare, field_map

PAPER = ROOT / "paper"


def compact_author(name):
    if ", " in name:
        surname, given = name.split(", ")
    elif name == "Laurens van der Maaten":
        surname, given = "van der Maaten", "Laurens"
    elif name == "Ulrike von Luxburg":
        surname, given = "von Luxburg", "Ulrike"
    else:
        given, surname = name.rsplit(" ", 1)
    initials = "".join(w[0].upper() for w in given.replace("-", " ").split())
    return surname + " " + initials


def publication(rec):
    if "doi" in rec:
        return r"\mbox{\textcolor{linkblue}{\url{https://doi.org/" + rec["doi"] + "}}}"
    return (r"\href{" + rec["url"] +
            r"}{\textcolor{linkblue}{\rowlabel{Publication record}{出版记录}}}")


def source(rec):
    volume = rec.get("volume", "")
    if "number" in rec:
        volume += "(" + rec["number"] + ")"
    pages = rec.get("pages", rec.get("eid"))
    if "journal" in rec:
        out = rec["journal"]
        if volume:
            out += " " + volume
        if pages:
            out += (":" if volume else ", pp ") + pages
        if rec.get("note", "").startswith("In Chinese"):
            out += " (in Chinese)"
        elif rec.get("note", "").startswith("Published online"):
            out += ". " + rec["note"]
    else:
        out = "In: " + rec["booktitle"]
        if rec.get("series"):
            out += ". " + rec["series"]
        if volume:
            out += " " + volume
        if pages:
            out += ", pp " + pages
    return out


def rendered():
    full = (PAPER / "references.bib").read_text(encoding="utf8")
    bib = field_map(full)
    blocks = {m[1]: m[0] for m in re.finditer(r"^@\w+\{([^,]+),\n.*?^\}", full, re.M | re.S)}
    keys, zh = [citation_keys((PAPER / filename).read_text(encoding="utf8"))
                for filename in ("witw.tex", "witw-zh.tex")]
    compare(zh, keys, "bilingual reference order")
    compare(set(keys) - set(bib), set(), "unknown references")
    results = [r"% Derived from paper/references.bib by scripts.witw.bibliography",
               r"\begin{thebibliography}{99}", r"\setlength{\itemsep}{4pt}",
               r"\interlinepenalty=10000\raggedright\urlstyle{same}"]
    for key in keys:
        rec = bib[key]
        by = ", ".join(compact_author(n) for n in rec["author"].split(" and "))
        results.append(r"\bibitem{" + key + "} " + by + " (" + rec["year"] + ") " +
                       rec["title"] + ". " + source(rec) + ". " + publication(rec))
    results.append(r"\end{thebibliography}")
    subset = "\n\n".join(blocks[key] for key in keys) + "\n"
    return keys, "\n".join(results) + "\n", subset


def build():
    keys, tex, subset = rendered()
    (PAPER / "witw-tables/references.tex").write_text(tex, encoding="utf8")
    (PAPER / "witw-references.bib").write_text(subset, encoding="utf8")
    print("Formatted", len(keys), "cited publications in first-citation order.")


if __name__ == "__main__":
    build()
