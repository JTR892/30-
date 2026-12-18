"""Audit the paired evidence, figure files, layout and the optional local atlas."""
import argparse
import json
import re
from collections import Counter
from fractions import Fraction
from math import comb,isclose
from pathlib import Path
from xml.etree import ElementTree
from statistics import mean
import numpy as np
from PIL import Image
from pypdf import PdfReader
from scripts.witw.tables import ROOT,DOCS,HOME,PUB,choose,single,read,avg,SEEDS,verify


def evidence():
    verify(HOME)
    # Rebuild ARI with exact rational arithmetic from all pair counts.
    cells=read(HOME/"pairs.csv")
    for r in cells:
        c=int(r["kept"])
        m=c+int(r["merged"])
        a=int(r["same"])
        allpairs=a+int(r["different"])
        assert allpairs==comb((959 if r["metric"]=="defect_ari" else 2209),2)
        assert int(r["split"])+c==a
        score=Fraction(2*(allpairs*c-m*a),allpairs*(a+m)-2*m*a)
        assert abs(float(score)-float(r["ari"]))<1e-12
    cn=read(HOME/"paired.csv")
    for metric,expected in [("defect_ari",(0,8,7,0)),("ari",(1,None,None,2))]:
        distinct=[r for r in choose(cn,metric=metric) if r["size"]!="1104" or r["fit"]=="common"]
        assert len(distinct)==15
        cnt=Counter((int(r["d_merged"])>0)*2+(int(r["d_split"])>0) for r in distinct)
        assert all(cnt[k]==v for k,v in enumerate(expected) if v is not None)
        assert all(int(r["d_split"])*int(r["d_merged"])!=0 for r in distinct)
    p=choose(read(HOME/"fit_shift.csv"),size=4416,metric="defect_ari")
    assert len(p)==3 and all(float(r["common_gain"])*float(r["own_gain"])>0 for r in p)
    assert [round(avg(p,k),5) for k in ("common_gain","own_gain","gain_shift")]==[.01903,-.00374,-.02276]
    s=single(read(HOME/"transitions.csv"),size=4416,seed=17,metric="defect_ari",model="spatial")
    assert [int(s[k]) for k in ("min_unmatched","changed_pairs","same_split","same_rejoined","diff_repaired","diff_merged")]==[225,125826,12407,11996,34259,67164]
    raw=read(HOME/"geometry.csv")
    for scope,wanted in (("threefold",(1.08,1.18,1.30,1.24,2.89)),("expanded",(1.67,1.96,2.46,2.78,8.20))):
        v=[]
        for numerator,den,starts in (("crossed",int,("B4p","B4")),("changed_pairs",lambda n:comb(n,2),("B4p","B4")),
                                     ("native_pair_changes",lambda n:comb(n,2),("B4p",))):
            for start in starts:
                records=choose(raw,scope=scope,start=start)
                v.append(round(100*mean(int(r[numerator])/den(int(r["n"])) for r in records),2))
        assert tuple(v)==wanted
    # Independent checks of the direction tests. Ties remain in the 32-run denominator.
    source=DOCS/"development_gray_objective_contrasts_20261214.csv"
    means=read(source)
    family=read(DOCS/"development_gray_objective_directions_20261214.csv")
    raw=[]
    for d in family:
        tails=[]
        for scope in ("threefold","expanded"):
            r=single(means,scope=scope,subset="all",contrast=d["contrast"])
            w=sum(float(r[f"pair{i}"])>1e-12 for i in range(1,33))
            assert w==int(r["wins"])
            tails.append(sum(comb(32,j) for j in range(w,33))/2**32)
        assert isclose(max(tails),float(d["p_joint"]),abs_tol=1e-12)
        raw.append(max(tails))
    adjusted=0
    for j,i in enumerate(sorted(range(len(raw)),key=lambda i:raw[i])):
        adjusted=max(adjusted,min(1.,raw[i]*(len(raw)-j)))
        assert isclose(adjusted,float(family[i]["p_holm"]),abs_tol=1e-12)
    assert len(family)==11 and not any(int(r["replicated"]) for r in family)
    for key,col,length in (("practical","practical",7),("decisions","passed",3)):
        a=read(DOCS/f"development_gray_objective_{key}_20261214.csv")
        assert len(a)==length and sum(int(r[col]) for r in a)==0
    gray=read(DOCS/"development_gray_objective_gray_fields_20261214.csv")
    for field,col,num in (("absolute","up",779),("ratio","same",620)):
        rows=[single(gray,scope="rc_train",region="boxes",reference=cl,field=field) for cl in ("气孔","未焊透")]
        assert sum(int(r[col]) for r in rows)==num and sum(int(r["total"]) for r in rows)==780
    audit=read(PUB/"projection_audit.csv")
    assert len(audit)==48 and sum(int(r["at_cap"]) for r in audit)==397
    assert sum(int(r["at_cap"]) for r in choose(audit,scope="expanded"))==384
    assert sum(int(r["maps"]) for r in audit)==1536
    assert sum(int(r["n"]) for r in read(PUB/"query_counts.csv"))==1203
    print("Exact ARI, pairs, both directions, grayscale counts, eleven Holm tests and projection totals agree.")


def vector_pdf(path,height):
    doc=PdfReader(path)
    page,=doc.pages
    assert abs(float(page.mediabox.width)*25.4/72-174)<.002
    assert abs(float(page.mediabox.height)*25.4/72-height)<.002 and height<=234
    objects=page["/Resources"].get_object()
    fonts=objects["/Font"].get_object()
    assert fonts
    for item in fonts.values():
        parent=item.get_object()
        assert parent["/Subtype"]=="/Type0"
        d=parent["/DescendantFonts"][0].get_object()["/FontDescriptor"].get_object()
        assert "/FontFile2" in d
    assert all(it.get_object().get("/Subtype")!="/Image" for it in objects["/XObject"].get_object().values())
    assert not re.search(r"/Users/|\.tiff?|\.npy|\.npz|\.xml|\.private|[0-9a-f]{64}",page.extract_text(),flags=re.I)


HEIGHTS={"Fig1":128,"Fig2":143,"Fig3":109,"Fig4":203,"Fig5":155,
         "Fig6":174,"FigS1":184,"FigS2":191,"FigS3":215}


def full_export(folder):
    labels=0
    panels=0
    meta=json.loads((folder/"layout.json").read_text())
    for ((name,h),count) in zip(HEIGHTS.items(),(3,3,2,6,4,6,2,4,12),strict=True):
        r=meta[name]
        assert (r["width_mm"],r["height_mm"])==(174,h) and not r["warnings"]
        assert "".join(r["panels"])=="abcdefghijkl"[:count]
        vector_pdf(folder/(name+".pdf"),h)
        svg=ElementTree.parse(folder/(name+".svg")).getroot()
        words=[t for t in svg.iter() if t.tag.endswith("}text")]
        sizes=[float(re.search(r"font-size:\s*([0-9.]+)px",e.attrib["style"])[1]) for e in words]
        assert min(sizes)>=8 and max(sizes)<=12 and len(words)==r["labels"]
        assert not any(e.tag.endswith("}image") for e in svg.iter())
        if name=="FigS3":
            collections=[g for g in svg.iter() if g.attrib.get("id","").startswith("PathCollection_")]
            drawn=sum(k.tag.endswith("}use") for g in collections for k in g.iter())
            assert drawn==1203*3,drawn
        labels+=len(words)
        panels+=count
        eps=(folder/(name+".eps")).read_text(encoding="latin1")
        assert "/FontType 42" in eps and "/FontType 3 " not in eps
        box=re.search(r"%%HiResBoundingBox: 0\.000000 0\.000000 ([\d.]+) ([\d.]+)",eps)
        assert abs(float(box[1])*25.4/72-174)<.002 and abs(float(box[2])*25.4/72-h)<.002
        with Image.open(folder/(name+".png")) as im:
            assert abs(im.width-174*300/25.4)<1.1 and abs(im.height-h*300/25.4)<1.1
            assert min(im.info["dpi"])>=299.9 and im.mode in ("RGB","RGBA")
            if im.mode=="RGBA": assert im.getextrema()[-1]==(255,255)
            pix=np.asarray(im.convert("RGB"))<243
            assert not np.any(pix[:2]) and not np.any(pix[-2:]) and not np.any(pix[:,:2]) and not np.any(pix[:,-2:])
    print(f"All {panels} panels, {labels} labels, vector files, 300 dpi proofs and 3,609 S3 marks verified.")
    path=folder/"Projection-atlas.pdf"
    if path.exists():
        doc=PdfReader(path)
        assert len(doc.pages)==128
        expected=[]
        for r in read(PUB/"query_counts.csv"):
            counts=[int(v) for v in list(r.values())[3:]]
            expected.extend([counts[k] for k in (5,4,3,1,2,6,0,7) if counts[k]]*3)
        assert sum(expected)==3609
        for i,page in enumerate(doc.pages):
            text=page.extract_text()
            assert f"Paired run {i//4+1:02d} of 32" in text
            assert f"Perplexity {(20,10,30,20)[i%4]}" in text
            assert ("20261220" if i%4==3 else "20261219") in text
            # Matplotlib emits large classes as reusable vector objects (Do)
            # and some rare-class symbols as inline filled paths (B).
            layers=re.findall(rb"0\.32 w(.*?)\nQ",page.get_contents().get_data(),re.S)
            points=[block.count(b" Do")+block.split().count(b"B") for block in layers]
            assert points==expected, i+1
        print("All 128 atlas pages checked in registered order.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--full",type=Path)
    args=cli.parse_args()
    evidence()
    for key,h in HEIGHTS.items():
        if key!="FigS3":
            vector_pdf(ROOT/"paper"/"figures"/"witw"/(key+".pdf"),h)
    if args.full: full_export(args.full)
