"""Rebuild manuscript tables and Online Resource 2 exclusively from shared aggregates."""
import argparse
import csv
import io
import json
from math import comb, isclose
from pathlib import Path
from statistics import mean
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED

from scripts.boundary_analysis import HOME, ROOT, DOCS, SIZES, SEEDS, read
from scripts.verify_boundary import verify

PUB=DOCS/"witw_20261219"
SCOPE=("threefold","expanded")
REFERENCE=(
 ("无缺陷","Study-defined no defect"),("气孔","Porosity"),
 ("未焊透","Incomplete penetration"),("未熔合","Lack of fusion"),("裂纹","Crack"),
 ("咬边","Undercut"),("内凹","Concavity"),("焊瘤","Overlap label"),("成形不良","Poor profile"))
RANGE=(("defect_ari","common"),("defect_ari","own"),("ari","common"),("ari","own"))
LABELS_ZH={en:zh for zh,en in REFERENCE}
LABELS_ZH.update({"Study-defined no defect":"无缺陷（研究定义）","Total":"合计","Mean":"均值",
                  "Largest minus smallest":"最大规模减最小规模","Three folds":"三折","One group":"单组",
                  "Cosine":"余弦","Euclidean":"欧氏",**{f"Fold {i}":f"第 {i} 折" for i in (1,2,3)}})


def choose(data,**conditions):
    return [r for r in data if all(str(r[k])==str(v) for k,v in conditions.items())]


def single(data,**conditions):
    r,=choose(data,**conditions)
    return r


def avg(rows,key):
    return mean(float(r[key]) for r in rows)


def math_number(v,digits=5,difference=False):
    text=format(v,("+" if difference else "")+f".{digits}f")
    return "$"+text+"$"


def signed_count(value):
    return "$"+format(int(value),"+,").replace(",", "{,}")+"$"


def row(*elements):
    cells=[rf"\rowlabel{{{t}}}{{{LABELS_ZH[t]}}}" if t in LABELS_ZH else str(t) for t in elements]
    return " & ".join(cells)+r"\\"


def emit(folder,name,lines):
    contents="% Rebuild with python -m scripts.witw.tables\n"+"\n".join(lines)+"\n"
    (folder/(name+".tex")).write_text(contents,encoding="utf8")


def build(folder):
    verify(HOME)
    folder.mkdir(parents=True,exist_ok=True)
    rc=json.loads((DOCS/"receipt_main_results_20261204.json").read_text())
    ref=rc["reference_counts"]
    cols=[ref[k] for k in ("train_1104","train_2208","train_4416","calibration","final")]
    assert all(set(c)==set(k for k,_ in REFERENCE) for c in cols)
    assert [sum(c.values()) for c in cols]==[1104,2208,4416,736,2209]
    assert sum(comb(v,2) for k,v in cols[-1].items() if k!="无缺陷")==100680
    assert sum(comb(v,2) for v in cols[-1].values())==881305
    rows=[row(en,*(f"{c[k]:,}" for c in cols)) for k,en in REFERENCE]
    rows+=[r"\midrule",row("Total",*(f"{sum(c.values()):,}" for c in cols))]
    emit(folder,"support",rows)

    p=read(HOME/"pairs.csv")
    diff=read(HOME/"paired.csv")
    cond=dict(size=4416,metric="defect_ari",fit="common")
    items=[]
    for seed in SEEDS:
        a,b=[single(p,model=m,seed=seed,**cond) for m in ("baseline","spatial")]
        d=single(diff,seed=seed,**cond)
        scores=single(rc["cells"],seed=seed,**cond)
        for val,k in ((a["ari"],"baseline"),(b["ari"],"spatial"),(d["d_ari"],"delta")):
            assert abs(float(val)-scores[k])<1e-12
        items.append(row(seed,math_number(float(a["ari"])),math_number(float(b["ari"])),
                         math_number(float(d["d_ari"]),difference=True),
                         *(signed_count(d[k]) for k in ("d_split","d_merged")),
                         *(math_number(100*float(d[k]),2,True) for k in ("d_split_rate","d_merge_rate"))))
    items+=[r"\midrule",row("Mean",*(math_number(rc["primary"][k],difference=(k=="delta"))
                           for k in ("baseline","spatial","delta")),r"\textemdash",r"\textemdash",
                           *(math_number(100*avg(choose(diff,**cond),k),2,True) for k in ("d_split_rate","d_merge_rate")))]
    emit(folder,"primary",items)
    interaction=[]
    rows=[]
    for n in SIZES:
        vals=[]
        for metric,fit in RANGE:
            cells=choose(diff,size=n,metric=metric,fit=fit)
            assert len(cells)==3
            vals.append(math_number(avg(cells,"d_ari"),difference=True))
        rows.append(row(f"{n:,}",*vals))
    for metric,fit in RANGE:
        record=single(rc["size_interactions"],metric=metric,fit=fit)
        for seed in SEEDS:
            large,small=(single(diff,seed=seed,size=n,metric=metric,fit=fit) for n in (4416,1104))
            actual=float(large["d_ari"])-float(small["d_ari"])
            assert abs(actual-single(record["by_seed"],seed=seed)["delta_large_minus_small"])<1e-12
        interaction.append(math_number(record["mean"],difference=True))
    rows+=[r"\midrule",row("Largest minus smallest",*interaction)]
    emit(folder,"scale",rows)

    readout=read(HOME/"readout.csv")
    neighbors=read(DOCS/"development_detail_depth_averages_20261214.csv")
    rows=[]
    for study,stream,metric in (("spatial_ab",3,"Cosine"),("detail_depth",32,"Euclidean")):
        if stream==32: rows.append(r"\midrule")
        for scope,name in zip(SCOPE,("Three folds","One group")):
            g=choose(readout,study=study,scope=scope)
            assert len(g)==stream
            vals=[avg(g,k) for k in ("no_gate","uniform","native","readout","backbone","full")]
            assert isclose(vals[3]+vals[4],vals[5],abs_tol=1e-12)
            if stream==32:
                for z,arm in enumerate(("A4","B4p","B4")):
                    assert abs(vals[z]-float(single(neighbors,scope=scope,subset="all",arm=arm)["ari"]))<1e-12
            rows.append(row(stream,metric,name,*(math_number(v,difference=k>=3) for k,v in enumerate(vals))))
    emit(folder,"readout",rows)
    rows=[]
    for scope,name in zip(SCOPE,("Three folds","One group")):
        values=[float(single(neighbors,scope=scope,subset="all",arm=arm)["near_rate"]) for arm in ("A4","B4p","B4")]
        rows.append(row(name,*(f"{v*100:.2f}" for v in values),math_number((values[2]-values[1])*100,2,True)))
    emit(folder,"neighbors",rows)
    audit=read(PUB/"projection_audit.csv")
    assert len(audit)==48 and sum(int(r["maps"]) for r in audit)==1536
    rows=[]
    for i,(scope,fold) in enumerate((("threefold","fold1"),("threefold","fold2"),
                                     ("threefold","fold3"),("expanded","fold1"))):
        g=choose(audit,scope=scope,fold=fold)
        counts=single(read(PUB/"query_counts.csv"),scope=scope,fold=fold)
        assert sum(int(v) for v in list(counts.values())[3:])==int(counts["n"])
        n=int(g[0]["n"])
        assert int(counts["n"])==n and len(g)==12
        nums=[single(g,readout=arm,perplexity=20,random_state=20261219) for arm in ("A4","B4p","B4")]
        values=[int(r["first_kept"])/int(r["first_total"]) for r in nums]
        rows.append(row(("Fold 1","Fold 2","Fold 3","One group")[i],f"{n:,}",*(f"{v*100:.2f}" for v in values),
                        f"{min(float(r['min_overlap']) for r in g)*100:.2f}--{max(float(r['max_overlap']) for r in g)*100:.2f}",
                        f"{sum(int(r['at_cap']) for r in g)} / 384"))
    emit(folder,"projection",rows)
    print("Six checked tabular blocks written")


def selected_files():
    d={"S1":[HOME/f"{stem}.csv" for stem in ("pairs","paired","fit_shift","occupancy","overlap","transitions")],
       "S2":[HOME/"geometry.csv",HOME/"readout.csv"],
       "S3":[HOME/"pore.csv",HOME/"external.csv"],"S4":[],
       "S5":[PUB/"projection_audit.csv",PUB/"query_counts.csv"]}
    tasks=(
      ("S2","spatial_ab",12,"contrasts"),
      ("S2","attention_budget",12,"contrasts criteria"),
      ("S2","attention_seeds",13,"contrasts directions practical attribution"),
      ("S2","kernel_scale",13,"contrasts directions practical attribution"),
      ("S2","gate_learning",14,"contrasts look decision"),
      ("S2","detail_depth",14,"averages contrasts directions practical decision"),
      ("S2","placement",14,"contrasts"),
      ("S3","frozen_reference",12,"averages contrasts criteria"),
      ("S4","gray_objective",14,"gray_fields pair_rates averages contrasts directions practical decisions"))
    for tab,name,day,fields in tasks:
        for stem in fields.split():
            d[tab].append(DOCS/f"development_{name}_{stem}_202612{day}.csv")
    return d


def package(target):
    """No paths, keys or per-image rows from the private archive."""
    catalog=[]
    target.parent.mkdir(exist_ok=True,parents=True)
    def add(name,blob):
        info=ZipInfo(name,(2026,12,19,0,0,0))
        info.compress_type=ZIP_DEFLATED
        out.writestr(info,blob)
    with ZipFile(target,"w") as out:
        for tab,files in selected_files().items():
            for f in files:
                rows=read(f)
                assert rows and None not in rows[0]
                catalog.append((tab,f.name,len(rows)))
                add(tab+"/"+f.name,f.read_bytes())
        add("README.md",(PUB/"data_dictionary.md").read_bytes())
        items=io.StringIO()
        w=csv.writer(items,lineterminator="\n")
        w.writerow(("table","file","rows"))
        w.writerows(catalog)
        add("index.csv",items.getvalue().encode())
    with ZipFile(target) as packet:
        assert packet.testzip() is None
        assert len(packet.namelist())==len(catalog)+2
    print("Online Resource 2",len(catalog),"CSV files",sum(v for _,_,v in catalog),"data rows")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder",type=Path,default=ROOT/"paper"/"witw-tables")
    cli.add_argument("--zip",type=Path)
    args=cli.parse_args()
    build(args.folder)
    if args.zip: package(args.zip)
