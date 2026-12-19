"""Check the two public manuscript editions and their linked vector figures."""
from collections import Counter
import re

from pypdf import PdfReader

from scripts.witw.verify import HEIGHTS, ROOT, vector_pdf

PAPER = ROOT / "paper"
NUMBER = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:\\%)?")
ANCHOR = re.compile(r"\\(cite|Fig|label|ref|plate|tabrows|url|href)\{([^}]+)\}")
SECTION = re.compile(r"\\(?:sub)?section\*?\{[^}]*\}")
EQUATION = re.compile(r"\\begin\{equation\}(.*?)\\end\{equation\}", re.S)


def check_source(stem):
    en, zh = [(PAPER / (stem + suffix + ".tex")).read_text(encoding="utf8")
              for suffix in ("", "-zh")]
    assert ANCHOR.findall(en) == ANCHOR.findall(zh), stem
    assert EQUATION.findall(en) == EQUATION.findall(zh), stem
    if stem == "witw-captions":
        sections = [re.findall(r"\\setcaption\{[^}]+\}\{.+", s) for s in (en, zh)]
        assert len(sections[0]) == 9
    else:
        sections = [SECTION.split(s)[1:] for s in (en, zh)]
    n = 0
    for i, (left, right) in enumerate(zip(*sections, strict=True), 1):
        # Language-specific word order can differ within a section. Retain signs and units.
        assert Counter(NUMBER.findall(left)) == Counter(NUMBER.findall(right)), (stem, i)
        n += len(NUMBER.findall(left))
    print(stem, len(sections[0]), "sections or captions,", n, "numeric tokens matched")
    return en


def clean(text):
    return re.sub(r"\s+", "", text)


def public_pdf(stem, pages, figures):
    pdf = PdfReader(PAPER / (stem + ".pdf"))
    assert len(pdf.pages) == pages, stem
    texts = [page.extract_text() for page in pdf.pages]
    assert clean(pdf.metadata.title) in clean(texts[0]), stem
    if stem.endswith("-zh"):
        assert all("焊缝射线图像" in page for page in texts), stem
    urls, plates = set(), []
    for page, text in zip(pdf.pages, texts):
        assert not re.search(r"\?\?|�|/Users/|\.private|\.np[yz]|\.tiff?|[a-f0-9]{64}", text, re.I)
        for ref in page["/Resources"]["/Font"].values():
            assert "/ToUnicode" in ref.get_object(), (stem, ref.get_object()["/BaseFont"])
        for ref in page.get("/Annots", []):
            action = ref.get_object().get("/A")
            if action and action.get_object().get("/S") == "/URI":
                urls.add(action.get_object()["/URI"])
        for ref in page["/Resources"].get("/XObject", {}).values():
            form = ref.get_object()
            assert form["/Subtype"] == "/Form", stem
            plates.append(round(float(form["/BBox"][3]) * 25.4 / 72))
    assert plates == [HEIGHTS[f"Fig{i}"] for i in figures], (stem, plates)
    print(stem, len(texts), "searchable pages,", len(plates), "public figures")
    return urls


def main():
    main_en = check_source("witw")
    check_source("witw-supplement")
    check_source("witw-captions")
    registry = (PAPER / "witw-tables/references.tex").read_text(encoding="utf8")
    cited = list(dict.fromkeys(re.findall(r"\\cite\{([^}]+)\}", main_en)))
    assert cited == re.findall(r"\\bibitem\{([^}]+)\}", registry)
    originals = set(re.findall(r"\\(?:href|url)\{([^}]+)\}", registry + main_en))
    assert len(cited) == 14
    for folder in ("witw", "witw-zh"):
        path = PAPER / "figures" / folder
        assert {f.stem for f in path.glob("*.pdf")} == set(HEIGHTS) - {"FigS3"}
        for name, height in HEIGHTS.items():
            if name != "FigS3":
                vector_pdf(path / (name + ".pdf"), height)
    for suffix in ("", "-zh"):
        assert public_pdf("witw" + suffix, 14, range(1, 7)) == originals
        public_pdf("ESM_1" + suffix, 4, ("S1", "S2"))
    print(len(cited), "cited records and all PDF link targets match the sources")


if __name__ == "__main__":
    main()
