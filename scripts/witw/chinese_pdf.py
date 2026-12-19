"""Embed Unicode maps for XeLaTeX's subsetted Fandol GB1 fonts without changing the page art."""
import argparse
from pathlib import Path
import subprocess

from fontTools.ttLib import TTFont
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, NameObject


def unicode_map(name, bits):
    # CIDSet bit i denotes an embedded character with CID i. Ignore .notdef (CID 0).
    cids = [i for i in range(1, 8 * len(bits)) if bits[i // 8] & (128 >> (i % 8))]
    source = subprocess.check_output(["kpsewhich", name + ".otf"], text=True).strip()
    with TTFont(source) as font:
        cmap = font.getBestCmap()
    # The same glyph can denote a character and a Kangxi radical. Our text uses characters.
    glyphs = {}
    for code, glyph in cmap.items():
        if glyph.startswith("cid") and not 0x2E80 <= code <= 0x2FDF:
            glyphs.setdefault(int(glyph[3:]), []).append(code)
    rows = []
    for cid in cids:
        code, = glyphs[cid]
        rows.append(f"<{cid:04X}> <{chr(code).encode('utf-16-be').hex().upper()}>")
    lines = ["/CIDInit /ProcSet findresource begin", "12 dict begin", "begincmap",
             "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
             f"/CMapName /{name}-UCS def", "/CMapType 2 def",
             "1 begincodespacerange", "<0000> <FFFF>", "endcodespacerange"]
    for i in range(0, len(rows), 100):
        block = rows[i:i+100]
        lines.extend([f"{len(block)} beginbfchar", *block, "endbfchar"])
    lines.extend(["endcmap", "CMapName currentdict /CMap defineresource pop", "end", "end", ""])
    stream = DecodedStreamObject()
    stream.set_data("\n".join(lines).encode("ascii"))
    return stream.flate_encode()


def embed(source, target):
    if source.resolve() == target.resolve():
        raise ValueError("Write the searchable edition to a separate file")
    writer = PdfWriter(clone_from=source)
    count = 0
    for page in writer.pages:
        for ref in page["/Resources"]["/Font"].values():
            font = ref.get_object()
            name = font["/BaseFont"].split("+")[-1].removesuffix("-Identity-H")
            if not name.startswith("Fandol") or "/ToUnicode" in font:
                continue
            descendant = font["/DescendantFonts"][0].get_object()
            assert font["/Encoding"] == "/Identity-H"
            assert descendant["/CIDSystemInfo"]["/Ordering"] == "GB1"
            bits = descendant["/FontDescriptor"]["/CIDSet"].get_data()
            font[NameObject("/ToUnicode")] = writer._add_object(unicode_map(name, bits))
            count += 1
    writer.write(target)
    doc = PdfReader(target)
    assert "焊缝射线图像" in doc.pages[0].extract_text()
    print(target.name, len(doc.pages), "pages,", count, "Fandol Unicode maps added")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    embed(args.input, args.output)
