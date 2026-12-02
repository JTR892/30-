"""Render the public FC-P05 aggregate summary as a Chinese vector figure with XeLaTeX."""

import argparse
import json
from math import ceil, floor
from pathlib import Path
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory


PREAMBLE = r"""\documentclass{article}
\usepackage[paperwidth=246mm,paperheight=131mm,left=5mm,right=5mm,top=3mm,bottom=3mm]{geometry}
\usepackage{fontspec,xeCJK,tikz}
\setmainfont{lmsans10-regular.otf}[BoldFont=lmsans10-bold.otf]
\setCJKmainfont{FandolHei-Regular.otf}[BoldFont=FandolHei-Bold.otf]
\definecolor{ink}{HTML}{1E303B}
\definecolor{quiet}{HTML}{485963}
\definecolor{teal}{HTML}{075E68}
\definecolor{pale}{HTML}{F5FAF9}
\definecolor{grid}{HTML}{D8E0E3}
\definecolor{blank}{HTML}{E5E8EB}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\begin{document}
\begin{tikzpicture}[x=1mm,y=-1mm,every node/.style={inner sep=0pt,outer sep=0pt,text=ink}]
\path[use as bounding box](0,0) rectangle(236,122);
"""

END = r"""\end{tikzpicture}
\end{document}
"""


def node(x, y, content, *, size=8, anchor="center", style=""):
    return (rf"\node[anchor={anchor},font=\fontsize{{{size}}}{{{size + 2}}}\selectfont,{style}]"
            rf" at ({x:.3f},{y:.3f}) {{{content}}};")


def line(x1, y1, x2, y2, options):
    return rf"\draw[{options}] ({x1:.3f},{y1:.3f}) -- ({x2:.3f},{y2:.3f});"


def text_label(value):
    replacements = {"%": r"\%", "_": r"\_", "&": r"\&", "#": r"\#", "$": r"\$",
                    "{": r"\{", "}": r"\}", "\\": r"\textbackslash{}",
                    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(replacements.get(c, c) for c in value)


def heatmap(data):
    classes = list(data["class_counts"])
    rates = {}
    for row in data["common_cross_ranking"] + data["common_within"]:
        a, b = row["class_a"], row["class_b"]
        rates[a, b] = rates[b, a] = row["mean_rate"]
    # Start at zero and round the upper end up to a whole 5 percentage points.
    upper = max(0.05, ceil(20 * max(r for r in rates.values() if r is not None)) / 20)
    x0, y0, w, h = 22, 24, 11.2, 7.5
    out = [node(0, 4, r"\textbf{A\quad 缺陷类别对的同簇率}", size=12, anchor="west"),
           node(0, 11.5, "24 个冻结模型等权，聚类中心均在 512 张共同训练图像上拟合。", size=8.5, anchor="west", style="text=quiet"),
           node(0, 20, "类别（张数）", size=7.5, anchor="west")]
    for i, a in enumerate(classes):
        y = y0 + i * h
        out.extend([node(x0 - 1.6, y + h / 2,
                         f"{text_label(a)} ({data['class_counts'][a]})", anchor="east"),
                    node(x0 + (i + .5) * w, y0 - 3.5, text_label(a), size=7.5)])
        for j, b in enumerate(classes):
            x = x0 + j * w
            rate = rates[a, b]
            fill = "blank" if rate is None else f"teal!{100 * rate / upper:.2f}!pale"
            out.append(rf"\fill[{fill}] ({x:.3f},{y:.3f}) rectangle ({x + w:.3f},{y + h:.3f});")
            if i == j:
                out.append(rf"\draw[ink,line width=.45pt] ({x + .2:.3f},{y + .2:.3f}) "
                           rf"rectangle ({x + w - .2:.3f},{y + h - .2:.3f});")
            content = "NA" if rate is None else f"{100 * rate:.1f}"
            color = "white" if rate is not None and rate / upper >= .65 else "ink"
            out.append(node(x + w / 2, y + h / 2, content, size=8.3, style=f"text={color}"))
    out.extend([node(0, 89, r"每格为对应类别组合中，分入同一簇的图像对百分比。", anchor="west", size=8.2),
                node(0, 95, "深框标示类内配对。一张裂纹图像无法组成类内对（NA）。", anchor="west", size=8.2),
                node(0, 104, "色阶", anchor="west", size=7.5, style="text=quiet")])
    for i in range(50):
        shade = 100 * i / 49
        out.append(rf"\fill[teal!{shade:.1f}!pale] ({11 + .6*i:.2f},102) rectangle ({11 + .6*(i + 1):.2f},105);")
    out.extend([node(10, 104, "0", anchor="east", size=7.5),
                node(42, 104, rf"{100*upper:.0f}\%", anchor="west", size=7.5)])
    return out


def composition(data):
    rows = sorted((row for row in data["contrast_means"] if row["fit"] == "common"),
                  key=lambda row: row["normal_count"])
    field = "change_in_small_minus_large"
    tick = .01
    ymin = min(0, floor(min(r[field + "_min"] for r in rows) / tick)) * tick
    ymax = max(0, ceil(max(r[field + "_max"] for r in rows) / tick)) * tick
    # Leave room for direct value labels above the whiskers.
    top, bottom = 25, 80
    ceiling = ymax + tick * .5

    def y(value):
        return bottom - (value - ymin) * (bottom - top) / (ceiling - ymin)

    x0, x1 = 133, 234
    out = [node(122, 4, r"\textbf{B\quad 无缺陷图像占比与预算对照}", size=12, anchor="west"),
           node(122, 11.5, f"每组均保留 {data['defect_count']} 张缺陷图，加入不同比例的无缺陷图。", size=8.5, anchor="west",
                style="text=quiet"),
           node(122, 19, "预算与规模的交互差（ARI）", anchor="west", size=8)]
    for t in range(round(ymin / tick), round(ymax / tick) + 1):
        value = tick * t
        style = "quiet,dashed,line width=.55pt" if t == 0 else "grid,line width=.35pt"
        out.append(line(x0, y(value), x1, y(value), style))
        out.append(node(x0 - 1.5, y(value), f"${value:.2f}$", size=7.5, anchor="east"))

    for i, row in enumerate(rows):
        x = x0 + (i + .5) * (x1 - x0) / len(rows)
        n = row["normal_count"]
        mean, low, high = (row[field + suffix] for suffix in ("", "_min", "_max"))
        error_style = "teal,line width=.95pt"
        out.append(line(x, y(low), x, y(high), error_style))
        if low < high:
            for limit in (low, high):
                out.append(line(x - 1.5, y(limit), x + 1.5, y(limit), error_style))
        out.append(rf"\filldraw[fill=teal,draw=white,line width=.4pt] ({x:.3f},{y(mean):.3f}) circle(1.25mm);")
        out.extend([node(x, y(high) - 2.3, f"${mean:+.5f}$", size=7.7, anchor="south", style="text=teal"),
                    node(x, bottom + 4.4, f"{n} 张", size=8.2),
                    node(x, bottom + 9, rf"{100 * n / (data['defect_count'] + n):.1f}\%", size=7.8)])
    out.extend([node((x0 + x1) / 2, 95, "纳入的无缺陷图像张数及其在评价子集中的占比", size=8),
                node(122, 102, f"点为均值，竖线为 {data['resampling_replicates']} 次抽样的最小值至最大值。", size=8.2,
                     anchor="west"), node(122, 108, "每次抽样先平均三个配对种子。两端使用固定子集。", size=8.2, anchor="west")])
    return out


def render(summary, output):
    data = json.loads(summary.read_text(encoding="utf-8"))
    elements = heatmap(data) + composition(data)
    elements.extend([line(0, 113, 234, 113, "grid,line width=.45pt"),
                     node(0, 119, r"交互差 $=(D_{512,512}-D_{2048,512})-(D_{512,128}-D_{2048,128})$。"
                          r"$D_{n,u}$ 为空间门控模型减基线模型的 ARI，$n$ 为训练图数，$u$ 为更新步数。",
                          size=8.2, anchor="west")])
    tex = PREAMBLE + "\n".join(elements) + "\n" + END
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "figure.tex").write_text(tex, encoding="utf-8")
        subprocess.run(["xelatex", "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error", "figure.tex"],
                       cwd=folder, check=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        copyfile(folder / "figure.pdf", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.summary, args.output)
