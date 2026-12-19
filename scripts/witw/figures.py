# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# (1a-c) Cohort, branches and readouts → cross-type inherit → param inherit
# (2a-c, 4a, 6a-f) paired points → PairedBoxScatter/plot_PairedBoxScatter1.R → param inherit
# (3a-b, 4b, 5a,c,d, S1a-b, S2b-d) effect dots → cross-type inherit → param inherit
# (4c, 5b, S2a) horizontal decomposition → BarComposition/plot_rewriting.py → param inherit
# (4d-f) ranked 9 by 9 cross-tabulations → heatmap/plot_composition.py → param inherit
# (S3a-l) fixed t-SNE point clouds → cross-type inherit → param inherit
# RULE: "native run" = load pre-rendered PNG via Image.open().ax.imshow().
#       "param inherit" = drawing function below that copies Class A/B/C values.
#       If a panel says "native run" and you write a drawing function, you broke the contract.
# Baselines from TingxiYu/academic-figure-skill. See THIRD_PARTY.md and Apache-2.0.txt.
# Adapted for journal width and lettering. The palette assignment uses normalized whitespace.

# Academic Figure Skill Typography Baseline — COPY VERBATIM, place at TOP of script
import matplotlib as mpl
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "figure.titlesize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
})

# Academic Figure Skill Nature/Cell/Science Color Palette -- COPY VERBATIM
CATEGORICAL = ["#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666"]
CATEGORICAL_EXTENDED = [
    "#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666",
    "#4393C3", "#D6604D", "#5AAE61", "#B35806", "#9970AB", "#999999",
]
DIVERGING = ["#2166AC", "#F7F7F7", "#B2182B"]
SEQUENTIAL  = ["#F7FBFF", "#6BAED6", "#08306B"]
ACCENT_RED  = "#B2182B"
GREY        = "#999999"
BLACK       = "#222222"

# Academic Figure Skill Export Baseline — COPY VERBATIM
mpl.rcParams.update({
    "pdf.fonttype": 42,         # TrueType font embedding
    "svg.fonttype": "none",     # editable text in SVG
    "savefig.bbox": "tight",    # trim whitespace
    "savefig.dpi": 300,
})

def save_cns_figure(fig, filename):
    """Standard Academic Figure Skill export: vector PDF + 300dpi PNG preview."""
    fig.savefig(f"{filename}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(f"{filename}.png", bbox_inches="tight", dpi=300)


import argparse
import csv
import hashlib
import json
import os
from itertools import combinations
from math import comb
from pathlib import Path
from statistics import mean

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap, to_rgb
import numpy as np

from scripts.verify_boundary import verify
from scripts.boundary_analysis import HOME, ROOT, DOCS, SIZES, SEEDS, read

# Per-journal overrides. Millimetre geometry fixes the canvas, including the outer margins.
mpl.rcParams.update({"xtick.labelsize": 8, "ytick.labelsize": 8, "ps.fonttype": 42,
                     "savefig.bbox": None, "savefig.pad_inches": 0, "hatch.linewidth": 0.4,
                     "svg.hashsalt": "witw-figures-20261219", "text.antialiased": True})
os.environ.setdefault("SOURCE_DATE_EPOCH", "1797638400")
MM = 25.4
WIDTH = 174
BLUE, RED, GREEN, AMBER, PURPLE, GRAY = CATEGORICAL
INK = "#172839"
SLATE = "#405365"
STEEL = "#778895"
LIGHT = "#CBD5DC"
WASH = "#F1F5F8"
PALE = "#EAF2FA"
LILAC = "#F2ECF8"
DARK_ORANGE = "#9E5103"
VIOLET = "#604184"
W = "#FFFFFF"
FIT = (("common", "Common"), ("own", "Full"))
METS = ("defect_ari", "ari")
SCOPES = ("threefold", "expanded")
NAMES = ("Three folds", "Single group")
CODES = {"baseline":"A", "spatial":"B"}
AREAS = ("All three folds", "One recorded group")
AXCOL = "#586675"
REPORT = {}


def rows(filename, expected):
    data = read(filename)
    assert len(data) == expected, filename
    return data


def dev(stem, day, expected):
    return rows(DOCS / f"development_{stem}_202612{day}.csv", expected)


def select(data, **kv):
    return [r for r in data if all(str(value) == r[key] for key, value in kv.items())]


def one(data, **kv):
    r, = select(data, **kv)
    return r


def vals(data, col):
    return np.array([float(r[col]) for r in data])


def signed(v, digits=5):
    s = f"{v:+.{digits}f}".replace("-", "−")
    return s if float(s.replace("−", "-")) != 0 else f"{0:.{digits}f}"


def mm_trans(start, end, a, b):
    return lambda v: start + (end-start)*(float(v)-a)/(b-a)


def graylevel(hexcode):
    c = np.array(to_rgb(hexcode))
    lum = np.where(c <= .04045, c/12.92, ((c+.055)/1.055)**2.4)
    return float(lum @ [.2126,.7152,.0722])


class Canvas:
    """Compose in physical units and keep labels editable at the final print size."""
    def __init__(self, key, h):
        self.name = key
        self.h = h
        self.fig = plt.figure(figsize=(WIDTH/MM, h/MM), dpi=300, facecolor=W)
        self.ax = self.fig.add_axes([0,0,1,1], xlim=(0,WIDTH), ylim=(h,0))
        self.ax.set_axis_off()
        self.texts = []
        self.sections = []
        self.warnings = []

    def t(self, x, y, s, fs=8, color=INK, bold=False, align="left", rot=0, **kw):
        tx = self.ax.text(x,y,str(s),ha=align,va="center",rotation=rot,fontsize=fs,
                          weight="bold" if bold else "normal",color=color,linespacing=1.2,
                          zorder=8,**kw)
        self.texts.append(tx)
        return tx

    def center(self,x,y,s,*a,**k):
        return self.t(x,y,s,*a,align="center",**k)

    def right(self,x,y,s,*a,**k):
        return self.t(x,y,s,*a,align="right",**k)

    def header(self,x,y,letter,title):
        self.sections.append(letter)
        self.t(x,y,letter,10.5,INK,True)
        self.t(x+5.5,y,title,9,INK,True)

    def line(self,x1,y1,x2,y2,c=LIGHT,w=.6,ls="-",z=2):
        self.ax.plot([x1,x2],[y1,y2],lw=w,c=c,ls=ls,solid_capstyle="butt",zorder=z)

    def curve(self,points,c=SLATE,w=.75,z=2):
        self.ax.plot(*zip(*points),color=c,lw=w,solid_joinstyle="round",zorder=z)

    def box(self,x,y,w,h,fc=W,ec="none",lw=.6,hatch=None,z=0):
        self.ax.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,
                                    linewidth=lw,hatch=hatch,zorder=z))

    def arrow(self,x,y,u,v,c=SLATE):
        self.ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle="-|>",shrinkA=0,
                          shrinkB=0,mutation_scale=7,lw=.8,fc=c,ec=c,zorder=3))

    def dot(self,x,y,c=BLUE,m="o",d=4.5,fill=True,lw=.85,z=5,edge=None):
        self.ax.plot(x,y,marker=m,ms=d,markeredgewidth=lw,ls="none",zorder=z,
                     markerfacecolor=c if fill else W,markeredgecolor=edge or c)

    def interval(self,x1,x2,y,col=BLUE,w=1,ls="-"):
        self.line(x1,y,x2,y,col,w,ls,z=3)
        self.line(x1,y-.7,x1,y+.7,col,.65,z=3)
        self.line(x2,y-.7,x2,y+.7,col,.65,z=3)

    def xaxis(self,x1,x2,y,low,high,ticks,label="",zero=None,fmt=None):
        fn = mm_trans(x1,x2,low,high)
        self.line(x1,y,x2,y,AXCOL,.6)
        for tick in ticks:
            self.line(fn(tick),y,fn(tick),y+1.1,AXCOL,.6)
            tx = (fmt(tick) if fmt else f"{tick:g}").replace("-","−")
            self.center(fn(tick),y+3.6,tx,color=SLATE)
        if label:
            self.center((x1+x2)/2,y+8.8,label,8.5)
        if zero is not None:
            self.line(fn(0),zero,fn(0),y,STEEL,.6,(0,(3,2)))
        return fn

    def sidekey(self,x,y,label,col=BLUE,symbol="o",fill=True,d=4.4):
        self.dot(x,y,col,symbol,d,fill)
        self.t(x+2.9,y,label,color=SLATE)

    def export(self,out,proof=True):
        self.fig.canvas.draw()
        renderer=self.fig.canvas.get_renderer()
        rects = [t.get_window_extent(renderer).transformed(self.ax.transData.inverted()) for t in self.texts]
        for tx,box in zip(self.texts,rects):
            if box.xmin<0 or box.xmax>WIDTH or box.ymin<0 or box.ymax>self.h:
                self.warnings.append(["clip",tx.get_text(),[round(float(v),2) for v in box.extents]])
        # Assess overlaps between printed labels at final scale.
        indices=sorted(range(len(rects)),key=lambda i:rects[i].xmin)
        for pos,i in enumerate(indices):
            a=rects[i]
            for j in indices[pos+1:]:
                b=rects[j]
                if b.xmin>=a.xmax: break
                if min(a.ymax,b.ymax)-max(a.ymin,b.ymin)>.18 and min(a.xmax,b.xmax)-b.xmin>.12:
                    self.warnings.append(["labels",self.texts[i].get_text(),self.texts[j].get_text(),
                                          *[round(float(k),1) for k in self.texts[i].get_position()]])
        report = dict(width_mm=WIDTH,height_mm=self.h,panels=self.sections,labels=len(self.texts),
                      min_pt=min(tx.get_fontsize() for tx in self.texts),warnings=self.warnings)
        REPORT[self.name]=report
        out.mkdir(exist_ok=True,parents=True)
        self.fig.savefig(out/(self.name+".pdf"),metadata={"Creator":"Weld radiograph study / Matplotlib","CreationDate":None})
        if proof:
            self.fig.savefig(out/(self.name+".png"),dpi=300)
            self.fig.savefig(out/(self.name+".svg"),metadata={"Date":None})
            self.fig.savefig(out/(self.name+".eps"),format="eps")
        print(self.name, self.h, "mm", len(self.texts), "labels",len(self.warnings),"layout flags",self.warnings[:6])
        plt.close(self.fig)


def compose_figure(key,height):
    # Physical offsets instead of equal grid cells keep exact axes for the shared rows.
    return Canvas(key,height)


def fig1():
    cfg=json.loads((ROOT/"config/receipt_main.v1.json").read_text())
    counts=json.loads((DOCS/"receipt_main_results_20261204.json").read_text())["reference_counts"]
    n=[sum(counts[key].values()) for key in ["train_4416","calibration","final"]]
    assert n==[4416,736,2209] and counts["final"]["无缺陷"]==1250
    assert cfg["sizes"]==list(SIZES) and [cfg[k] for k in ("image_size","updates","batch_size","k")]==[[128,192],276,16,9]
    c=compose_figure("Fig1",128)
    c.header(2,4,"a","Study population and recorded image groups")
    c.right(172,4,"7,361 distinct images",8.5,SLATE,True)
    # Branches reflect data roles, not proportional areas.
    c.line(36,10,140,10,STEEL,.8)
    for x in (36,88,140):
        c.arrow(x,10,x,14)
    for (x,w,ctr,top,mid,bottom,bg) in (
        (2,68,36,"Training   4,416","1,104  /  2,208  /  4,416","Nested subsets  ·  327 groups",PALE),
        (73,30,88,"Reserved","736 unused","328 groups",WASH),
        (106,66,139,"Final evaluation   2,209","959 defect  /  1,250 no-defect","980 groups",LILAC)):
        c.box(x,14.7,w,18.6,bg)
        c.center(ctr,18.4,top,8.7,INK,True)
        c.center(ctr,24,mid,8.5,INK)
        c.center(ctr,29.7,bottom,8,SLATE)
    c.line(2,37.3,172,37.3)
    c.header(2,42.1,"b","Paired ResNet-18 encoders")
    c.right(172,42.1,"3 sizes  ×  3 seeds  ×  2 models",8,SLATE)
    c.box(2,51,33,25,WASH)
    c.center(18.5,55.2,"16-bit image",8.5,INK,True)
    c.center(18.5,60.5,"128 × 192")
    c.center(18.5,66.3,"Stage 4 features",8,SLATE)
    c.center(18.5,71.6,"512 × 4 × 6",8,SLATE)
    c.line(35,63.5,39,63.5,SLATE,.75)
    c.line(39,52,39,72.5,SLATE,.75)
    for y in (52,72.5):
        c.arrow(39,y,43.5,y)
        c.arrow(122.5,y,128,y)
    c.box(44,46.7,78,10.6,PALE)
    c.t(47,52,"A",9,BLUE,True)
    c.t(53,52,"Baseline",8.5,BLUE,True)
    c.right(119,52,"Unweighted feature map",8.2)
    c.box(44,60.3,78,24.4,LILAC)
    c.t(47,65,"B",9,PURPLE,True)
    c.t(53,65,"Spatial gate",8.5,PURPLE,True)
    c.right(119,65,"98 extra parameters",8,SLATE)
    c.t(47,71.6,"Channel mean and maximum")
    c.arrow(87,71.6,91,71.6,PURPLE)
    c.t(93,71.6,"7 × 7 convolution")
    c.t(47,78.8,"Sigmoid")
    c.arrow(59.5,78.8,64,78.8,PURPLE)
    c.t(66,78.8,"4 × 6 weights")
    c.arrow(85,78.8,89.5,78.8,PURPLE)
    c.t(91.5,78.8,"Pointwise product")
    for y,fc in [(52,PALE),(72.5,LILAC)]:
        c.box(128.5,y-5.3,43.5,10.6,fc)
        c.center(150.25,y-1.9,"Global mean pooling",8)
        c.center(150.25,y+2.1,"512 features",8,INK,True)
    c.line(2,88.6,172,88.6)
    c.header(2,93.2,"c","Learning and evaluation")
    c.right(172,93.2,"Batch of 16 images  ·  276 updates per model",8,SLATE)
    for y,label,head,mid,end in [
        (102.5,"Training","Two views per image","Projection to 64 features","NT-Xent loss"),
        (114.5,"Clustering","512 normalized features","9 centers from training images","Nearest center")]:
        c.t(2,y,label,8.4,INK,True)
        for x,w,s in [(22,45,head),(73,51,mid),(130,42,end)]:
            c.box(x,y-4.4,w,8.8,WASH)
            c.center(x+w/2,y,s,8.2)
        for x in [67.5,124.5]:c.arrow(x,y,x+4.9,y)
    c.center(87,123.6,"Lock all predictions before linking reference labels and calculating the adjusted Rand index.",8,SLATE)
    return c


def common_full(c,x1,x2,y,shared=False,bold=False):
    """Two x coordinates at one categorical row. The vertical offset disambiguates close fits."""
    if shared:
        assert abs(x2-x1)<1e-8
        c.dot(x1,y,SLATE,"o",5.6,False)
        c.dot(x1,y,SLATE,"o",1.9,True,lw=.4,z=6)
    else:
        c.line(x1,y-.86,x2,y+.86,STEEL,1.25 if bold else .8,z=3)
        c.dot(x1,y-.86,BLUE,"o",4.2 if bold else 3.7,False)
        c.dot(x2,y+.86,PURPLE,"s",3.8 if bold else 3.3,True,lw=.65)


def fit_legend(c,x,y):
    c.sidekey(x,y,"Common fit",BLUE,"o",False)
    c.sidekey(x+24,y,"Full fit",PURPLE,"s",True,3.7)
    common_full(c,x+42,x+42,y,True)
    c.t(x+45,y,"Identical fits",color=SLATE)


def fig2():
    d=rows(HOME/"fit_shift.csv",18)
    c=compose_figure("Fig2",143)
    c.header(2,4,"a","Primary comparison on 959 defect images")
    c.sidekey(113,4,"Baseline (A)",BLUE)
    c.sidekey(140,4,"Spatial gate (B)",PURPLE,"D",True,4.1)
    c.t(2,11,"Seed",8,SLATE,True)
    c.t(22,11,"4,416 training images   /   common fit",8,SLATE)
    c.right(171.5,11,"B − A",8,SLATE,True)
    x=c.xaxis(22,145,39.8,-.065,.045,[-.06,-.04,-.02,0,.02,.04],"Adjusted Rand index (ARI)",zero=14)
    group=select(d,metric="defect_ari",size=SIZES[-1])
    for i,seed in enumerate((*SEEDS,"Mean")):
        y=16.8+i*6.25
        bold=seed=="Mean"
        if bold: c.box(1.6,y-2.9,170.8,5.8,WASH)
        g=group if bold else [one(group,seed=seed)]
        xa,xb=(x(vals(g,k).mean()) for k in ("a_common","b_common"))
        diff=vals(g,"common_gain").mean()
        c.t(2,y,seed,8,INK,bold)
        c.line(xa,y,xb,y,STEEL,1.3 if bold else .9)
        c.dot(xa,y,BLUE,d=5.1 if bold else 4.6)
        c.dot(xb,y,PURPLE,"D",4.7 if bold else 4.2)
        c.right(171.5,y,signed(diff),8.5,INK,bold)
    c.line(2,53.4,172,53.4)
    c.header(2,59,"b","Named defects  (n = 959)")
    c.header(90,59,"c","All images  (n = 2,209)")
    c.line(87,57,87,131)
    for panel,(left,metric) in enumerate(zip((2,90),METS)):
        c.t(left,65,"Train",8,SLATE,True)
        c.right(left+22,65,"Seed",8,SLATE,True)
        x=c.xaxis(left+26,left+81,130.5,-.16,.16,[-.16,-.08,0,.08,.16],zero=67.6)
        c.center(left+53.5,65,"ARI difference  (B − A)",8,SLATE,True)
        for j,n in enumerate(SIZES):
            y0=70.3+j*20.65
            c.t(left,y0,f"{n:,}",8,INK,True)
            if j: c.line(left,y0-3.25,left+81,y0-3.25)
            for i,seed in enumerate((*SEEDS,"Mean")):
                y=y0+i*4.88
                bold=seed=="Mean"
                g=select(d,metric=metric,size=n)
                if not bold: g=[one(g,seed=seed)]
                if bold: c.box(left+11,y-2.25,70,4.5,WASH)
                c.right(left+22,y,seed,8,INK if bold else SLATE,bold)
                a,b=(float(vals(g,k).mean()) for k in ("common_gain","own_gain"))
                assert max(abs(a),abs(b))<=.16
                common_full(c,x(a),x(b),y,n==1104,bold)
    fit_legend(c,56,139.8)
    return c


def fig3():
    data=rows(HOME/"paired.csv",36)
    c=compose_figure("Fig3",109)
    c.header(2,4,"a","Named defects  (n = 959)")
    c.header(90,4,"b","All images  (n = 2,209)")
    # Fixed label destinations in units of the axes, with leader lines. Data are never jittered.
    loc=[
      [(2.9,-13.8),(-11,23),(20,-3),(-21,20),(12.4,-15.1),(-7,-6),(-1,14),(39,-34),(30,-31),
       (-18,-4),(5,6),(30,-12),(18,-25),(-6,14),(-17,7.6)],
      [(12,11),(-18,7.5),(19,-31),(-16,36.8),(.5,12),(6,-14),(-8,-9),(42,-34),(36,-30),
       (-22,22),(-10,32),(24,-46),(31,-36),(-5,13),(-13,13)]]
    symbols=("o","s","^")
    cols=(GRAY,BLUE,PURPLE)
    top,bottom=11,85
    c.center(3.5,(top+bottom)/2,"Change in same-class split rate (pp)",8.5,rot=90)
    for panel,(left,metric) in enumerate(zip((14,99),METS)):
        right=left+72
        x=c.xaxis(left,right,bottom,-25,45,[-20,0,20,40],zero=top)
        y=mm_trans(bottom,top,-50,40)
        c.line(left,top,left,bottom,AXCOL)
        c.box(left,y(0),x(0)-left,bottom-y(0),WASH)
        c.line(left,y(0),right,y(0),STEEL,.6,(0,(3,2)))
        for tick in (-50,-25,0,20,40):
            c.line(left-1.1,y(tick),left,y(tick),AXCOL)
            c.right(left-1.9,y(tick),str(tick).replace("-","−"),color=SLATE)
        g=[r for r in select(data,metric=metric) if r["fit"]=="common" or int(r["size"])>1104]
        g=sorted(g,key=lambda r:(int(r["size"]),int(r["seed"]),r["fit"]))
        assert len(g)==15
        # A marked inset shares the same two variables but has separate printed ticks.
        xi=mm_trans(left+46,left+71,-2,1)
        yi=mm_trans(top+21,top,-4,2)
        c.box(x(-2),y(2),x(1)-x(-2),y(-4)-y(2),"none",SLATE,.6,z=3)
        c.box(xi(-2),yi(2),25,21,W,LIGHT,.7)
        c.line(xi(0),yi(2),xi(0),yi(-4),STEEL,.5,"--")
        c.line(xi(-2),yi(0),xi(1),yi(0),STEEL,.5,"--")
        for k in [-2,0,1]:
            c.center(xi(k),yi(-4)+3.6,str(k).replace("-","−"),color=SLATE)
        for k in [-4,0,2]:
            c.right(xi(-2)-1.1,yi(k),str(k).replace("-","−"),color=SLATE)
        counts=[0,0,0,0]
        for r,(lx,ly) in zip(g,loc[panel]):
            a,b=(float(r[k])*100 for k in ("d_merge_rate","d_split_rate"))
            assert -25<=a<=45 and -50<=b<=40 and a*b!=0
            counts[int(a>0)*2+int(b>0)] += 1
            n=int(r["size"])
            j=SIZES.index(n)
            col=cols[j]
            xx,yy=x(a),y(b)
            if -2<=a<=1 and -4<=b<=2:
                c.dot(xx,yy,col,symbols[j],1.9,r["fit"]=="own",lw=.4)
                c.dot(xi(a),yi(b),col,symbols[j],4.0,r["fit"]=="own",lw=.7)
                if panel:
                    c.right(xi(a)-2.2,yi(b),r["seed"],8,col)
                elif j==1:
                    if r["fit"]=="own": c.t(xi(a)+2,yi(b)+.55,r["seed"],8,col)
                else: c.t(xi(a)+2,yi(b)-.95,r["seed"],8,col)
                continue
            xt,yt=x(lx),y(ly)
            dxy=np.hypot(xt-xx,yt-yy)
            c.line(xx,yy,xt-(xt-xx)*1.8/dxy,yt-(yt-yy)*1.8/dxy,STEEL,.57,z=2)
            c.center(xt,yt,r["seed"],8,col,bbox=dict(facecolor=W,edgecolor="none",pad=.16))
            c.dot(xx,yy,col,symbols[j],4.8 if j==2 else 4.1,
                  r["fit"]=="own" or j==0,lw=.81,z=5 if r["fit"]=="common" else 6)
        c.t(left+2.2,75.8,"Both lower",8,SLATE,True)
        c.t(left+2.2,80.5,f"{counts[0]} of {len(g)}",8,SLATE)
        if not panel: assert counts==[0,8,7,0]
        else: assert counts[0]==1 and counts[3]==2
    c.center(91.5,94,"Change in different-class merge rate (pp)",8.5)
    c.line(2,98.8,172,98.8)
    for x,label,col,sym in zip((5,43,64),["1,104 (same fit)","2,208","4,416"],cols,symbols):
        c.sidekey(x,104,label,col,sym)
    c.sidekey(91,104,"Common",SLATE,"s",False)
    c.sidekey(113,104,"Full",SLATE,"s",True)
    c.right(172,104,"Labels indicate seeds",8,SLATE)
    return c


def segment_key(c,x,y,label,col,hatch=None):
    c.box(x,y-1.15,4.25,2.3,col,SLATE,.34,hatch=hatch,z=3)
    c.t(x+5.6,y,label,8,SLATE)


def fig4():
    oc=rows(HOME/"occupancy.csv",72)
    tr=rows(HOME/"transitions.csv",36)
    tab=rows(HOME/"overlap.csv",36)
    n=959
    c=compose_figure("Fig4",203)
    c.header(2,4,"a","Largest share (%)")
    c.header(77,4,"b","Unmatched")
    c.header(115,4,"c","Changed pairs (%)")
    c.t(2,11,"Train",8,SLATE,True)
    c.right(21.5,11,"Seed",8,SLATE,True)
    c.center(26.5,11,"Net",8,SLATE,True)
    c.center(51,11,"Share of 959 images",color=SLATE)
    c.center(93,11,"Image count",color=SLATE)
    c.center(144,11,"Share of 459,361 pairs",color=SLATE)
    xa=c.xaxis(32,71,106,30,90,[30,50,70,90])
    xb=c.xaxis(78,101,106,0,310,[0,150,300])
    xc=c.xaxis(116,159,106,0,30,[0,10,20,30])
    cols=(PURPLE,"#CCA8D4","#92C1E5",BLUE)
    hatches=(None,"////","\\\\",None)
    colkeys=("same_split","same_rejoined","diff_repaired","diff_merged")
    for k in (74.5,113.3):
        c.line(k,9,k,105)
    c.line(2,14,172,14)
    for i,ntrain in enumerate(SIZES):
        y0=17.55+i*30.2
        c.t(2,y0,f"{ntrain:,}",8,INK,True)
        if i: c.line(2,y0-3.6,172,y0-3.6,STEEL,.7)
        for j,seed in enumerate(SEEDS):
            y1=y0+9.7*j
            c.right(21.5,y1+2.27,seed,8,SLATE)
            if j: c.line(13,y1-2.6,172,y1-2.6,LIGHT,.42)
            for k,model in enumerate(CODES):
                y=y1+4.55*k
                cond=dict(size=ntrain,seed=seed,model=model,metric="defect_ari")
                r=one(tr,**cond)
                sh=[100*float(one(oc,fit=fit,**cond)["largest_share"]) for fit,_ in FIT]
                c.center(26.5,y,CODES[model],8,(BLUE,PURPLE)[k],True)
                common_full(c,xa(sh[0]),xa(sh[1]),y,ntrain==1104)
                val=int(r["min_unmatched"])
                assert 0<=val<=310
                c.line(xb(0),y,xb(val),y,STEEL,.75)
                c.dot(xb(val),y,SLATE,"o",3.3)
                c.right(111.1,y,val,8,SLATE)
                start=0
                for key,col,hatch in zip(colkeys,cols,hatches):
                    end=start+int(r[key])
                    xx,xx1=(xc(100*t/comb(n,2)) for t in (start,end))
                    if end>start:
                        c.box(xx,y-1.2,xx1-xx,2.4,col,SLATE if hatch else "none",.30,hatch,z=3)
                    start=end
                if not start: c.line(xc(0),y-1.15,xc(0),y+1.15,STEEL,.5)
                assert start==int(r["changed_pairs"]) and abs(start/comb(n,2)-float(r["changed_rate"]))<1e-10
                c.right(172,y,f"{100*start/comb(n,2):.2f}",8,SLATE)
    fit_legend(c,4,116.9)
    for x,y,txt,col,hatch in zip([77,77,126,126],[114.7,119.4,114.7,119.4],
                              ["Same type split","Same type reunited","Different types separated","Different types merged"],
                              cols,hatches):
        segment_key(c,x,y,txt,col,hatch)
    c.line(2,123.5,172,123.5)
    c.t(2,128.6,"Spatial gate   /   4,416 training images",8.6,INK,True)
    c.right(172,128.6,"Clusters ranked by size within each fit",8,SLATE)
    shade=LinearSegmentedColormap.from_list("square-root",SEQUENTIAL,N=1024)
    c.center(3.25,165.6,"Common-fit rank",8,SLATE,rot=90)
    step=5.36
    sy=141.5
    for left,seed,letter in zip([11.7,67.1,122.5],SEEDS,"def"):
        r=one(tab,model="spatial",size=4416,metric="defect_ari",seed=seed)
        table=np.fromstring(r["counts"],sep=" ",dtype=int).reshape(9,9)
        assert table.sum()==n and table.max()<=720
        for axis,fit in ((1,"common"),(0,"own")):
            dist=one(oc,model="spatial",size=4416,metric="defect_ari",seed=seed,fit=fit)
            np.testing.assert_array_equal(table.sum(axis=axis),[int(dist[f"n{k}"]) for k in range(1,10)])
        c.header(left-.2,136,letter,f"Seed {seed}")
        for k in range(9):
            c.right(left-1.4,sy+step*(k+.5),k+1,color=SLATE)
            c.center(left+step*(k+.5),sy+9*step+2.65,k+1,color=SLATE)
        for (i,j),v in np.ndenumerate(table):
            color=shade(float(np.sqrt(v/720))) if v else W
            xx,yy=left+j*step,sy+i*step
            c.box(xx,yy,step,step,color,LIGHT,.42)
            if v:
                fg=W if graylevel(color)<.215 else INK
                c.center(xx+step/2,yy+step/2,v,8,fg)
    c.center(90,197.9,"Full-fit rank",8,SLATE)
    c.t(2,197.9,"Images per cell",8,SLATE)
    for k,val in enumerate([1,80,320,720]):
        xx=25.3+k*12.2
        c.box(xx,196.65,4.6,2.5,shade(float(np.sqrt(val/720))),LIGHT,.3)
        c.t(xx+5.25,197.9,val,8,SLATE)
    c.right(172,197.9,"Blank cells contain zero images",8,SLATE)
    return c


def geometry_rates(raw,scope):
    a=select(raw,scope=scope,start="B4p")
    b=select(raw,scope=scope,start="B4")
    assert len(a)==len(b)==(96 if scope=="threefold" else 32)
    for u in a:
        v=one(b,fold=u["fold"],pair=u["pair"])
        assert u["native_pair_changes"]==v["native_pair_changes"] and u["n"]==v["n"]
        assert u["native_pair_rate"]==v["native_pair_rate"]
    pieces=[]
    for records in (a,b):
        n=vals(records,"n")
        parts=np.array([vals(records,k)/n for k in ("short","missed_direction","crossed")])
        np.testing.assert_allclose(parts.sum(axis=0),1,rtol=0,atol=1e-13)
        np.testing.assert_allclose(parts[2],vals(records,"cross_rate"))
        pieces.append(100*parts.mean(axis=1))
    pairs=100*np.array([vals(a,"pair_rate").mean(),vals(b,"pair_rate").mean(),vals(a,"native_pair_rate").mean()])
    return pieces,pairs


def mean_interval(c,r,x,y,color=BLUE,sym="o",key="seed",d=4.4):
    lo,hi=(float(r[k]) for k in ((key+"_lo",key+"_hi") if key else ("lo","hi")))
    c.interval(x(lo),x(hi),y,color,1)
    c.dot(x(float(r["mean"])),y,color,sym,d,lw=.65)


def scope_label(c,left,y,index):
    c.t(left,y,["Three folds   ·   192 images","Single group   ·   1,011 images"][index],8,INK,True,bbox=dict(facecolor=W,edgecolor="none",pad=.8))


def fig5():
    look=dev("gate_learning_look",14,96)
    depth=dev("detail_depth_contrasts",14,60)
    learn=dev("gate_learning_contrasts",14,20)
    raw=rows(HOME/"geometry.csv",256)
    c=compose_figure("Fig5",155)
    c.header(2,4,"a","Response to local perturbation")
    c.header(90,4,"b","Boundary crossings at fixed centers")
    c.t(2,10.5,"Annotated minus rotated region, adjusted for position",8,SLATE)
    segment_key(c,90,10.5,"Too short",BLUE)
    segment_key(c,113,10.5,"Long enough, no crossing","#BBD6EE","///")
    segment_key(c,156,10.5,"Crossed",PURPLE)
    c.line(87,2,87,69)
    xa=c.xaxis(23,82,59,-.5,.04,[-.5,-.4,-.3,-.2,-.1,0],"Angular difference (degrees)",zero=19.8)
    xb=c.xaxis(106,155.8,59,0,100,[0,25,50,75,100],"Images (%)")
    c.line(2,71.8,172,71.8)
    c.line(87,75.3,87,152.5)
    c.header(2,77,"c","Pairs with changed assignments")
    c.header(90,77,"d","Clustering by defect type")
    c.t(2,83.3,"U and B share the same trained encoder",8,SLATE)
    c.t(90,83.3,"Each readout uses its own fitted centers",8,SLATE)
    xc=c.xaxis(31,70.5,141,0,9,[0,3,6,9],"Pairs (%)")
    xd=c.xaxis(103,155,141,-.011,.020,[-.01,0,.01,.02],"Difference in eight-class ARI",zero=92.8)
    for i,scope in enumerate(SCOPES):
        yy=16.9+i*21.4
        scope_label(c,2,yy,i)
        scope_label(c,90,yy,i)
        c.right(172,yy,"Crossed",8,SLATE)
        parts,rates=geometry_rates(raw,scope)
        for j,(arm,col,sym) in enumerate(zip(("A","B"),(BLUE,PURPLE),("o","D"))):
            r=one(look,metric="angle",arm=arm,scope=scope,stat="adjusted")
            y=yy+6.3+j*6.5
            c.t(2,y,("A   Baseline","B   Gate")[j],8,col)
            mean_interval(c,r,xa,y,col,sym)
            c.center(53,y,signed(float(r["mean"]))+"°",8,col)
            c.t(90,y,("U to B","B to U")[j],8,SLATE)
            p=0.
            for val,fc,hatch in zip(parts[j],(BLUE,"#BBD6EE",PURPLE),(None,"///",None)):
                c.box(xb(p),y-1.8,xb(p+val)-xb(p),3.6,fc,SLATE if hatch else "none",.32,hatch)
                p+=val
            c.right(172,y,f"{parts[j][-1]:.2f}%",8,PURPLE,True)
        yy=89.1+i*26.05
        scope_label(c,2,yy,i)
        scope_label(c,90,yy,i)
        for j,(label,col,sym,v) in enumerate(zip(("U centers, U to B","B centers, B to U","Separate centers"),
                                             (BLUE,PURPLE,INK),("o","D","s"),rates)):
            y=yy+6.4+j*6.6
            c.t(2,y,label,8,SLATE)
            c.line(xc(0),y,xc(v),y,STEEL,.85)
            c.dot(xc(v),y,col,sym,4.1)
            c.right(84,y,f"{v:.2f}%",8,col,True)
        for j,(key,label) in enumerate(zip(("B4-A4","B4-B4p","B4p-A4","BF"),("B − A","B − U","U − A","B − F"))):
            y=yy+5.4+j*4.97
            col=(INK,PURPLE,BLUE,SLATE)[j]
            r=one(depth if j<3 else learn,scope=scope,subset="all",contrast=key)
            if j==3:
                alt=one(depth,scope=scope,subset="all",contrast="B4-F4")
                np.testing.assert_allclose([float(alt[k]) for k in ("mean","seed_lo","seed_hi")],
                                           [float(r[k]) for k in ("mean","seed_lo","seed_hi")])
            c.t(90,y,label,8,col,j==1)
            mean_interval(c,r,xd,y,col,("s","D","o","^")[j],d=3.85)
            c.right(172,y,signed(float(r["mean"])),8,col,j==1)
    return c


PORE_ARMS=(("oriented_gate","N","No gate"),
           ("oriented_gate","Z","Original gate"),
           ("oriented_gate","M","Centered gate"),
           ("oriented_gate","G","Gradient"),
           ("oriented_gate","R","Orientation"),
           ("cross_stage_gate","C","Two stages, 50%"),
           ("readout_balance","L","Two stages, 25%"),
           ("readout_balance","R","Two stages, 75%"))


def fig6():
    d=rows(HOME/"pore.csv",48)
    c=compose_figure("Fig6",174)
    c.t(2,4,"Seed",8,SLATE,True)
    for xx,s,m in zip((14,26,38),SEEDS,("o","s","^")):
        c.sidekey(xx,4,str(s),SLATE,m,False,3.6)
    c.sidekey(52,4,"Mean",INK,"D",True,4.3)
    c.right(172,4,"Percentages in row labels give the stage 3 contribution",8,SLATE)
    den=((460,82,724),(80660,10878,148240))
    for i,scope in enumerate(SCOPES):
        top=11+i*82
        c.line(2,top-1.85,172,top-1.85)
        c.t(2,top+3,NAMES[i],8.6,INK,True)
        c.t(2,top+8.7,("67 P  /  20 IP","545 P  /  148 IP")[i],8,SLATE)
        for j,(col,label,color) in enumerate(zip(("cross","ip","pore"),
                                       ("P and IP","Within IP","Within P"),(PURPLE,BLUE,GREEN))):
            left=32.8+47.9*j
            right=left+40.4
            c.header(left,top+3,"abcdef"[3*i+j],label)
            direction="Lower" if not j else "Higher"
            c.center((left+right)/2,top+8.7,f"{den[i][j]:,} pairs   ·   {direction} is better",8,SLATE)
            x=c.xaxis(left,right,top+69,0,100,[0,25,50,75,100])
            for tick in [0,25,50,75,100]:
                c.line(x(tick),top+12,x(tick),top+69,LIGHT,.44,z=1)
            for k,(study,arm,name) in enumerate(PORE_ARMS):
                y=top+15.8+k*6.82
                if not j: c.t(2,y,name,8,INK)
                if k in (3,5) and not j: c.line(2,y-3.44,172,y-3.44,LIGHT,.48)
                g=[one(d,scope=scope,arm=arm,study=study,seed=s) for s in SEEDS]
                values=100*vals(g,col+"_hits")/vals(g,col+"_pairs")
                assert np.all(vals(g,col+"_pairs")==den[i][j])
                np.testing.assert_allclose(values,100*vals(g,col),rtol=0,atol=1e-10)
                for off,v,m in zip((-2.24,-.88,.55),values,("o","s","^")):
                    c.dot(x(v),y+off,SLATE,m,3.27,False,.72)
                c.dot(x(values.mean()),y+2.11,color,"D",4.45,True,.48,6,W)
        if i==0: c.center(100.9,top+77.2,"Co-assignment (%)",8,SLATE)
    c.center(101,170,"Co-assignment (%)",8,SLATE)
    return c


def fig_s1():
    table=dev("frozen_reference_contrasts",12,76)
    d=select(table,subset="all")
    c=compose_figure("FigS1",184)
    c.t(2,4,"Stage 3 readout",9,INK,True)
    c.header(46,4,"a","Three folds")
    c.header(111,4,"b","Single group")
    c.line(2,8.2,172,8.2)
    c.t(2,13,"Comparison",8,SLATE,True)
    c.center(34,13,"Region",8,SLATE,True)
    xs=[]
    for left in (46,111):
        c.center(left+21.5,13,"ARI difference",8,SLATE,True)
        c.right(left+61,13,"Estimate",8,SLATE,True)
        x=c.xaxis(left,left+42,148,-.15,.21,[-.15,-.05,0,.10,.20],zero=16.3)
        xs.append(x)
        for t in (-.1,.1):
            c.line(x(t),16.3,x(t),148,LIGHT,.36,z=1)
    c.line(108.7,10,108.7,153)
    data=[r["contrast"] for r in select(d,scope="threefold")]
    assert len(set(data))==len(data)==19
    ref=("Whole","Selected","Rotated")
    for i,key in enumerate(data):
        y=19.8+6.8*i+2.3*(i>=12)+2.3*(i>=15)
        if i in (3,6,9,12,15,17): c.line(2,y-(4.55 if i in (12,15) else 3.4),172,y-(4.55 if i in (12,15) else 3.4))
        if i<2: c.box(1.6,y-3.32,170.8,6.65,PALE if i==0 else WASH)
        c.t(2,y,key.replace("-"," − "),8,INK,i<2)
        c.center(34,y,ref[i%3] if i<15 else ("Sel. − all" if i in (15,17) else "Sel. − rot."),8,SLATE)
        for panel,(scope,x) in enumerate(zip(SCOPES,xs)):
            r=one(d,scope=scope,contrast=key)
            mu=float(r["mean"])
            v=[float(r[f"seed{n}"]) for n in SEEDS if r[f"seed{n}"]]
            assert len(v)==(3 if i<12 else 0)
            if v:
                assert abs(mean(v)-mu)<1e-10 and min(v)>=-.15 and max(v)<=.21
                for s,(value,sym) in enumerate(zip(v,("o","s","^"))):
                    c.dot(x(value),y-2.05+1.32*s,SLATE,sym,2.85,False,lw=.66)
            ym=y+1.86 if v else y
            if not panel:
                assert -.15<=float(r["lo"])<=mu<=float(r["hi"])<=.21
                c.interval(x(r["lo"]),x(r["hi"]),ym,BLUE,.95)
            else:
                assert not r["lo"] and not r["hi"]
            c.dot(x(mu),ym,BLUE if not panel else PURPLE,"D",3.84)
            c.right(107+65*panel,y,signed(mu),8,INK,i<2)
    for x,label,m in zip((4,25,46),SEEDS,("o","s","^")):
        c.sidekey(x,158,f"Seed {label}",SLATE,m,False,3.4)
    c.sidekey(73,158,"Estimate",INK,"D",True,3.9)
    c.interval(98,106,158,BLUE)
    c.t(108,158,"95% interval over groups",8,SLATE)
    c.line(2,162.4,172,162.4)
    for i,s in enumerate((
        "P = ImageNet with input normalization. U = same encoder without ImageNet normalization.",
        "B1–3 = ungated, B4–6 = original gate, B7–9 = centered gate during training on weld images.",
        "Each triplet uses the whole image, the selected region (Sel.) and its 180° rotation (rot.), in that order.")):
        c.t(2,167.3+i*5.6,s,8,SLATE)
    return c


WINDOW_NAMES=(
    ("F1","Base"),("G1","Base, windowed"),
    ("F2","Gate"),("G2","Gate, windowed"),
    ("F20","Gate, uniform"),("F2s","Gate, shifted"),
    ("F3","Decoupled base"),("F4","Decoupled gate"),
    ("F40","Decoupled, uniform"),("F4s","Decoupled, shifted"))
DIRECTION_NAMES=("Window, base","Window, gate","Gate, windowed","Loss, base","Loss, gate","Gate, new loss",
                "Both changes","Window interaction","Loss interaction","Learned vs uniform","Learned vs shifted")


def fig_s2():
    fields=dev("gray_objective_gray_fields",14,144)
    rates=dev("gray_objective_pair_rates",14,20)
    d=dev("gray_objective_contrasts",14,56)
    directions=dev("gray_objective_directions",14,11)
    c=compose_figure("FigS2",191)
    c.header(2,4,"a","Local contrast after windowing")
    c.header(90,4,"b","Between-type co-assignment")
    c.line(86.8,2,86.8,76.5)
    cols=(BLUE,"#D8E1EA",PURPLE)
    patterns=(None,"///",None)
    for left,name,co,ha in zip((2,26,53),("Increased","Unchanged","Decreased"),cols,patterns):
        segment_key(c,left,11,name,co,ha)
    xa=c.xaxis(22,83,49.8,0,100,[0,25,50,75,100],"Images (%)")
    for i,(cl,name) in enumerate((("气孔","Porosity"),("未焊透","Incomplete penetration (IP)"))):
        y0=16.7+17*i
        for j,key in enumerate(("absolute","ratio")):
            r=one(fields,scope="rc_train",reference=cl,region="boxes",field=key)
            n=int(r["total"])
            assert n==int(r["available"])
            if not j:c.t(2,y0,f"{name}   ·   {n} images",8,INK,True)
            y=y0+5+j*5.8
            c.t(2,y,["Absolute","Relative"][j],8,SLATE)
            k=0
            for f,co,ha in zip(("up","same","down"),cols,patterns):
                w=int(r[f])
                if w:
                    c.box(xa(100*k/n),y-1.93,xa(100*(k+w)/n)-xa(100*k/n),3.86,co,SLATE if ha else "none",.32,ha)
                k+=w
            assert k==n
    c.line(2,62,83,62)
    c.t(2,65.8,"Counts in the same order as the bars",8,SLATE,True)
    for i,(cl,short) in enumerate((("气孔","Porosity"),("未焊透","IP"))):
        c.t(2,70.55+i*4.65,short,8,SLATE)
        for j,key in enumerate(("absolute","ratio")):
            r=one(fields,scope="rc_train",reference=cl,region="boxes",field=key)
            c.t(23+32*j,70.55+i*4.65,("Abs. " if not j else "Rel. ")+" / ".join(r[k] for k in ("up","same","down")),8,INK)
    c.sidekey(123,10.5,"Three folds",BLUE)
    c.sidekey(147,10.5,"Single group",PURPLE,"^")
    xb=c.xaxis(129.5,170.5,67,30,80,[30,40,50,60,70,80],"Co-assignment (%)")
    for t in [30,40,50,60,70,80]:
        c.line(xb(t),13.2,xb(t),67,LIGHT,.42)
    for i,(arm,label) in enumerate(WINDOW_NAMES):
        y=16+i*5.23
        if i in (2,4,6): c.line(90,y-2.6,172,y-2.6)
        c.t(90,y,arm,8,INK,True)
        c.t(97.5,y,label,8,SLATE)
        for j,scope in enumerate(SCOPES):
            value=100*float(one(rates,arm=arm,scope=scope)["cross"])
            assert 30<=value<=80
            c.dot(xb(value),y-.79+1.54*j,(BLUE,PURPLE)[j],("o","^")[j],3.64,lw=.62)
    c.line(2,80,172,80)
    c.header(2,85.5,"c","Three folds")
    c.header(105,85.5,"d","Single group")
    c.right(172,85.5,"Both settings",8,SLATE,True)
    c.t(2,92,"Contrast",8,SLATE,True)
    c.t(21,92,"Factor",8,SLATE,True)
    c.right(172,92,"Holm P",8,SLATE,True)
    xs=[]
    for i,(l,u) in enumerate(((52,95),(107,150))):
        c.center((l+u)/2,92,"Eight-class ARI difference",8,SLATE,True)
        x=c.xaxis(l,u,162,-.025,.075,[-.025,0,.025,.05,.075],zero=95)
        xs.append(x)
    for i,(row,label) in enumerate(zip(directions,DIRECTION_NAMES)):
        key=row["contrast"]
        y=98.4+i*5.88
        if i in (3,7,9): c.line(2,y-2.94,172,y-2.94)
        c.t(2,y,key.replace("-"," − "),8,INK,True)
        c.t(21,y,label,8,SLATE)
        for j,scope in enumerate(SCOPES):
            r=one(d,scope=scope,subset="all",contrast=key)
            x=xs[j]
            assert -.025<=float(r["seed_lo"])<=float(r["seed_hi"])<=.075
            mean_interval(c,r,x,y if j else y-.77,(BLUE,PURPLE)[j],("o","^")[j],d=3.64)
            if not j:
                assert -.025<=float(r["group_lo"])<=float(r["group_hi"])<=.075
                c.interval(x(r["group_lo"]),x(r["group_hi"]),y+1.01,SLATE,.85,(0,(2,1.1)))
            else:
                assert not r["group_lo"] and not r["group_hi"]
        c.right(172,y,f'{float(row["p_holm"]):.4f}',8,INK)
    c.interval(5,15,172,BLUE)
    c.t(17,172,"95% interval over paired seeds",8,SLATE)
    c.interval(79,89,172,SLATE,.85,(0,(2,1.1)))
    c.t(91,172,"95% interval over recorded groups",8,SLATE)
    c.line(2,176,172,176)
    c.t(2,180.3,"J = (G2 − G1) − (F2 − F1)      I = (F4 − F3) − (F2 − F1)",8,SLATE)
    c.t(2,185.8,"Windowing uses each image’s 1st and 99th percentiles. The new loss decouples the positive term.",8,SLATE)
    return c


# S3 uses only the sealed projection bundle, and is kept out of the public tree.
TASKS=(("threefold","fold1",51),("threefold","fold2",71),
       ("threefold","fold3",70),("expanded","fold1",1011))
ARMS=("A4","B4p","B4")
ARM_LABELS=("A   Ungated","U   Uniform readout","B   Learned gate")
OPTIONS=((20,20261219),(10,20261219),(30,20261219),(20,20261220))
TYPE_KEY=(
    ("Concavity",VIOLET,"D"),("Undercut",DARK_ORANGE,"v"),
    ("Poor profile","#00635F","P"),("Incomplete penetration",RED,"^"),
    ("Lack of fusion",BLUE,"s"),("Porosity","#718994","o"),
    ("Overlap label",GREEN,"X"),("Crack",INK,"*"))
DEFAULT_PLOTS=(fig1,fig2,fig3,fig4,fig5,fig6,fig_s1,fig_s2)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(dest,data):
    with dest.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,list(data[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def verify_bundle(folder,output=None):
    maps=folder/"coordinates"
    colors=folder/"colors"
    seal=json.loads((maps/"sealed.json").read_text())
    proof=json.loads((colors/"verified.json").read_text())
    assert proof["lock"]==digest(maps/"sealed.json") and proof["checked"]==384
    assert proof["at"]>=seal["frozen"]
    for r in seal["files"]:
        assert digest(maps/r["archive"])==r["projection"]
    for name,sha in proof["files"].items(): assert digest(colors/name)==sha
    assert len(proof["files"])==4 and len(seal["files"])==128
    assert digest(maps/"settings.json")==seal["settings"] and digest(maps/"technical.csv")==seal["technical"]
    cfg=json.loads((maps/"settings.json").read_text())
    assert cfg["specification"]==digest(DOCS/"witw_20261219"/"design.md")
    assert cfg["options"]==[list(x) for x in OPTIONS]
    tech=rows(maps/"technical.csv",1536)
    support=rows(colors/"support.csv",4)
    public=[]
    for scope,fold,n in TASKS:
        labels=np.load(colors/f"{scope}-{fold}.npy",allow_pickle=False)
        counts=np.bincount(labels,minlength=8)
        np.testing.assert_array_equal(counts,[int(v) for v in list(one(support,scope=scope,fold=fold).values())[3:]])
        assert len(labels)==n
        for arm in ARMS:
            for option,(p,rs) in enumerate(OPTIONS):
                sub=select(tech,scope=scope,fold=fold,arm=arm,option=option,perplexity=p,random_state=rs,n=n)
                assert sorted(int(r["pair"]) for r in sub)==list(range(1,33))
                assert np.all(vals(sub,"neighbors_total")==n*5)
                keep=vals(sub,"neighbors_kept")/vals(sub,"neighbors_total")
                kl=vals(sub,"kl")
                it=vals(sub,"iterations")
                primary=one(sub,pair=1)
                assert np.isfinite(kl).all() and 250<min(it)<=max(it)<=2000
                assert 0<=min(keep)<=max(keep)<=1
                public.append(dict(scope=scope,fold=fold,n=n,readout=arm,perplexity=p,random_state=rs,
                     maps=len(sub),min_steps=int(it.min()),max_steps=int(it.max()),at_cap=int((it==2000).sum()),
                     min_kl=kl.min(),median_kl=np.median(kl),max_kl=kl.max(),
                     min_overlap=keep.min(),median_overlap=np.median(keep),max_overlap=keep.max(),
                     first_steps=primary["iterations"],first_kl=primary["kl"],
                     first_kept=primary["neighbors_kept"],first_total=primary["neighbors_total"]))
    if output:
        output.mkdir(parents=True,exist_ok=True)
        save_csv(output/"projection_audit.csv",public)
        save_csv(output/"query_counts.csv",support)
    print("S3 verified",len(tech),"maps and",len(public),"summary rows")
    return public


def fig_s3(folder,pair=1,option=0):
    p,rs=OPTIONS[option]
    c=compose_figure("FigS3",215)
    c.t(2,4,f"Paired run {pair:02d} of 32",9,INK,True)
    c.right(172,4,f"t-SNE    /    Perplexity {p}    /    Projection seed {rs}",8,SLATE)
    c.line(2,8.3,172,8.3)
    x0=24.2
    width=48.2
    for j,title in enumerate(ARM_LABELS):
        c.center(x0+j*49.7+width/2,13.3,title,8.5,(BLUE,SLATE,PURPLE)[j],True)
    for i,(scope,fold,n) in enumerate(TASKS):
        y0=18.1+43.8*i
        h=42.2
        c.t(2,y0+16.1,f"Fold {i+1}" if i<3 else "Single",8.5,INK,True)
        if i==3:c.t(2,y0+20.4,"group",8.5,INK,True)
        c.t(2,y0+25.6,f"n = {n:,}",8,SLATE)
        fstem=f"{scope}-{fold}"
        labels=np.load(folder/"colors"/(fstem+".npy"),allow_pickle=False)
        with np.load(folder/"coordinates"/f"{fstem}-{pair:02}.npz",allow_pickle=False) as packet:
            for j,arm in enumerate(ARMS):
                v=packet[f"{arm}_{option}"].astype(float)
                assert v.shape==(n,2) and np.isfinite(v).all()
                left=x0+j*49.7
                c.box(left,y0,width,h,W,LIGHT,.57)
                letter="abcdefghijkl"[3*i+j]
                c.sections.append(letter)
                c.t(left+1.28,y0+2.35,letter,9.65,INK,True)
                # Isotropic display transform. No reflection of the underlying ordinate or jitter.
                span=np.ptp(v,axis=0)
                scale=min((width-5.6)/span[0],(h-8.3)/span[1])
                v-=v.min(axis=0)+span/2
                x=left+width/2+scale*v[:,0]
                y=y0+h/2+1.5-scale*v[:,1]
                # Draw common categories first. All points retain the same coordinates and opacity.
                for k in (5,4,3,1,2,6,0,7):
                    _,color,symbol=TYPE_KEY[k]
                    sel=labels==k
                    if not np.any(sel):continue
                    size=(4.55 if i<3 else 2.52)*(1.35 if k==7 else 1.)
                    c.ax.scatter(x[sel],y[sel],s=size**2,marker=symbol,
                                 facecolors=color,edgecolors=W,linewidths=.32,zorder=4)
    c.line(2,195.3,172,195.3)
    for pos,k in enumerate([5,3,4,7,0,1,2,6]):
        title,color,symbol=TYPE_KEY[k]
        c.sidekey((6,40,91,137)[pos%4],200.7+(pos//4)*6.2,title,color,symbol,True,4.3)
    c.center(87,212,"Each panel has its own axes. Symbols indicate the reference type after projection.",8,SLATE)
    return c


def atlas(folder,dest):
    with PdfPages(dest,metadata={"Title":"Development query projections | All paired runs and settings",
                                 "CreationDate":None}) as pdf:
        for pair in range(1,33):
            for opt in range(4):
                c=fig_s3(folder,pair,opt)
                pdf.savefig(c.fig)
                plt.close(c.fig)
            if not pair%4: print("Atlas",pair*4,"pages",flush=True)
        assert pdf.get_pagecount()==128


def localize(canvas, labels, font):
    """Replace labels after drawing, leaving the marks and coordinates intact."""
    for text in canvas.texts:
        original = text.get_text()
        if original in labels:
            text.set_text(labels[original])
            text.set_fontfamily(["Arial", font])
    return canvas


def main():
    parser=argparse.ArgumentParser(description="Render the frozen analyses at 174 mm width")
    parser.add_argument("output",type=Path)
    parser.add_argument("--pdf-only",action="store_true")
    parser.add_argument("--private",type=Path,help="sealed bundle with coordinates and colors")
    parser.add_argument("--atlas",action="store_true")
    parser.add_argument("--s3-only",action="store_true")
    parser.add_argument("--zh",action="store_true",help="Use Chinese manuscript labels")
    parser.add_argument("--zh-font",default="STHeiti",help="CJK TrueType sans family for --zh")
    args=parser.parse_args()
    if (args.atlas or args.s3_only) and not args.private:
        parser.error("S3 requires an archived private bundle")
    if args.atlas and args.zh:
        parser.error("The 128-page private audit atlas uses the original English labels")
    if args.private and args.output.resolve().is_relative_to(ROOT):
        parser.error("Individual development projections must stay outside the repository")
    args.output.mkdir(exist_ok=True,parents=True)
    verify(HOME)
    labels = {}
    if args.zh:
        mpl.font_manager.findfont(args.zh_font, fallback_to_default=False)
        labels = json.loads(Path(__file__).with_name("labels-zh.json").read_text(encoding="utf8"))
    if not args.s3_only:
        for func in DEFAULT_PLOTS:
            localize(func(),labels,args.zh_font).export(args.output,proof=not args.pdf_only)
    if args.private:
        verify_bundle(args.private,args.output/"aggregate")
        localize(fig_s3(args.private),labels,args.zh_font).export(args.output,proof=not args.pdf_only)
    assert all(not r["warnings"] and r["min_pt"]>=8 and r["height_mm"]<=234 for r in REPORT.values())
    (args.output/"layout.json").write_text(json.dumps(REPORT,indent=2)+"\n")
    if args.atlas:
        atlas(args.private,args.output/"Projection-atlas.pdf")


if __name__=="__main__":
    main()
