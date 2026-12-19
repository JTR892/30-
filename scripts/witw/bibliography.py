"""Format the cited subset of the existing BibTeX registry in order of appearance."""
import re
from scripts.verify_literature import field_map,ROOT


def compact_author(name):
    if ", " in name:
        surname,given=name.split(", ")
    elif name=="Laurens van der Maaten":
        surname,given="van der Maaten","Laurens"
    else:
        given,surname=name.rsplit(" ",1)
    initials="".join(w[0].upper() for w in given.replace("-"," ").split())
    return surname+" "+initials


def build():
    folder=ROOT/"paper"
    bib=field_map((folder/"references.bib").read_text())
    tex=(folder/"witw.tex").read_text()
    citations=re.findall(r"\\cite\{([^}]+)\}",tex)
    keys=list(dict.fromkeys(key.strip() for group in citations for key in group.split(",")))
    assert set(keys)<=set(bib)
    results=[r"% Derived from paper/references.bib by scripts.witw.bibliography",
             r"\begin{thebibliography}{99}",r"\setlength{\itemsep}{4pt}"]
    for key in keys:
        rec=bib[key]
        names=[compact_author(n) for n in rec["author"].split(" and ")]
        by=", ".join(names) if len(names)<=10 else (", ".join(names[:6])+" et al")
        location=rec.get("journal",rec.get("booktitle"))
        pages=rec["pages"]
        if "volume" in rec:
            source=location+" "+rec["volume"]+":"+pages
        else:
            source=location+", pp "+pages
        if rec.get("doi"):
            suffix=r"\url{https://doi.org/"+rec["doi"]+"}"
        else:
            suffix=r"\href{"+rec["url"]+r"}{\textcolor{linkblue}{\rowlabel{Publication record}{出版记录}}}"
        results.append(r"\bibitem{"+key+"} "+by+" ("+rec["year"]+") "+rec["title"]+". "+source+". "+suffix)
    results.append(r"\end{thebibliography}")
    (folder/"witw-tables/references.tex").write_text("\n".join(results)+"\n")
    print("Formatted",len(keys),"cited records")


if __name__=="__main__": build()
