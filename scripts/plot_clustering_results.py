"""Plot formal and development clustering results from public aggregates."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from verify_receipt_main_counts import verify


ROOT = Path(__file__).resolve().parents[1]
INK = "#17242E"
MUTED = "#526675"
GRID = "#DCE4E8"
BASE = "#687B8B"
GATE = "#076D6C"
ALTERNATE = "#9B4D1E"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "axes.edgecolor": GRID,
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "pdf.fonttype": 42,
        "pdf.use14corefonts": False,
        "svg.fonttype": "none",
    }
)


def json_file(relative_path):
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))


def draw_export(fig, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".pdf":
        fig.savefig(output, metadata={"Creator": "plot_clustering_results.py", "CreationDate": None})
    else:
        fig.savefig(output, dpi=300)


def subtitle(ax, text):
    ax.set_title(text, loc="left", pad=10)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="both", length=0)
    ax.set_axisbelow(True)


def formal_panel_pair(ax, rows):
    subtitle(ax, "a   Preregistered primary comparison")
    displayed = [(f"Seed {r['seed']}", r) for r in rows]
    displayed.append(("Mean", {field: mean(r[field] for r in rows) for field in ("baseline", "spatial", "delta")}))
    for level, (_, row) in enumerate(displayed):
        highlighted = level == len(rows)
        weight = 2.1 if highlighted else 1.2
        size = 67 if highlighted else 48
        ax.hlines(level, row["baseline"], row["spatial"], color="#A7B5BE", linewidth=weight, zorder=2)
        ax.scatter(row["baseline"], level, s=size, color=BASE, marker="o", edgecolor="white", lw=0.55, zorder=3)
        ax.scatter(row["spatial"], level, s=size, color=GATE, marker="D", edgecolor="white", lw=0.55, zorder=3)
        ax.text(
            1.025, level, f"{row['delta']:+.5f}".replace("-", "−"),
            transform=ax.get_yaxis_transform(), va="center", fontsize=8.1,
            fontweight="bold" if highlighted else "normal", color=INK if highlighted else MUTED,
        )
    ax.text(1.025, -0.91, "Δ ARI", transform=ax.get_yaxis_transform(), fontsize=7.7, color=MUTED)
    ax.axhline(len(rows) - 0.49, color=GRID, linewidth=0.7)
    ax.axvline(0, color="#A7B5BE", linewidth=0.8, linestyle=(0, (3, 3)))
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.set_ylim(len(displayed) - 0.48, -0.85)
    ax.set_xlim(-0.062, 0.044)
    ax.set_xticks([-0.06, -0.03, 0, 0.03])
    ax.set_yticks(list(range(len(displayed))), [label for label, _ in displayed])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xlabel("Defect ARI")
    ax.legend(
        [
            Line2D([], [], marker="o", color=BASE, linestyle="none", markersize=5.5),
            Line2D([], [], marker="D", color=GATE, linestyle="none", markersize=5.5),
        ],
        ["ResNet18", "Spatial gate"],
        ncol=2, loc="upper left", bbox_to_anchor=(0, -0.20), frameon=False,
        fontsize=8, borderaxespad=0, handletextpad=0.22, columnspacing=1.1,
    )


def formal_panel_scale(ax, rows, sizes, seeds):
    subtitle(ax, "b   Paired effect across training sizes")
    index = {(r["fit"], r["size"], r["seed"]): r["delta"] for r in rows}
    for fit, label, color, marker, offset in (
        ("common", "Common 1,104-image fit", GATE, "o", -0.085),
        ("own", "All images in each training size", ALTERNATE, "s", 0.085),
    ):
        x = [j + offset for j in range(len(sizes))]
        sets = [[index[fit, size, seed] for seed in seeds] for size in sizes]
        for center, values in zip(x, sets):
            ticks = [center + index * 0.035 for index in (-1, 0, 1)]
            ax.scatter(ticks, values, color=color, marker=marker, s=16, alpha=0.55, linewidth=0, zorder=2)
        ax.plot(
            x, [mean(values) for values in sets], color=color, marker=marker, label=label,
            linewidth=1.75, markersize=5.0, markeredgecolor="white", markeredgewidth=0.55, zorder=3,
        )
    ax.axhline(0, color="#A7B5BE", linewidth=0.8, linestyle=(0, (3, 3)))
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_xlim(-0.29, len(sizes) - 0.70)
    ax.set_ylim(-0.085, 0.091)
    ax.set_yticks([-0.08, -0.04, 0, 0.04, 0.08])
    ax.set_xticks(list(range(len(sizes))), [f"{size:,}" for size in sizes])
    ax.set_xlabel("Training images")
    ax.set_ylabel("Spatial gate − baseline ARI")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.20), frameon=False, fontsize=7.7, borderaxespad=0)


def formal_figure():
    plan = json_file("config/receipt_main.v1.json")
    counts = json_file("docs/receipt_main_pair_totals_20261204.json")
    report = json_file("docs/receipt_main_results_20261204.json")
    verify(plan, counts, report)
    sizes = plan["sizes"]
    seeds = [setting["initialization_seed"] for setting in plan["repeats"]]
    rows = [r for r in report["cells"] if r["metric"] == "defect_ari"]
    primary = sorted(
        (r for r in rows if r["fit"] == "common" and r["size"] == sizes[-1]),
        key=lambda row: row["seed"],
    )
    fig = plt.figure(figsize=(8.65, 4.02))
    fig.subplots_adjust(left=0.097, right=0.984, top=0.770, bottom=0.282)
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": (1, 1.06), "wspace": 0.57})
    fig.text(0.097, 0.929, "Spatial gating and weld-defect clustering", fontsize=16, fontweight="bold")
    fig.text(
        0.097, 0.875,
        f"RC-M01  ·  {report['defect_count']:,} final radiographs  ·  eight named defect types",
        color=MUTED, fontsize=9,
    )
    formal_panel_pair(left, primary)
    formal_panel_scale(right, rows, sizes, seeds)
    fig.text(
        0.097, 0.035,
        "Small marks denote seeds and the lines connect seed means in panel b. The two fits coincide at 1,104 images.",
        color=MUTED, fontsize=7.5,
    )
    return fig


def development_figure(csv_path, candidate, controls, title, *, candidate_label, control_labels):
    with csv_path.open(newline="", encoding="utf-8") as stream:
        records = [r for r in csv.DictReader(stream) if r["subset"] == "nonpore"]
    scopes = {"threefold": "Three-fold development", "expanded": "Expanded single group"}
    labels = {"ari": "Adjusted Rand index", "nmi": "Normalized mutual information"}
    index = {(r["scope"], r["fold"], r["seed"], r["arm"]): r for r in records}
    fig = plt.figure(figsize=(8.65, 4.07))
    fig.subplots_adjust(left=0.104, right=0.978, top=0.752, bottom=0.278)
    axes = fig.subplots(1, 2, gridspec_kw={"wspace": 0.52})
    fig.text(0.104, 0.927, title, fontsize=15, fontweight="bold")
    fig.text(0.104, 0.871, "Development only  ·  seven non-porosity defect types", color=MUTED, fontsize=9)
    for ax, (metric, label) in zip(axes, labels.items()):
        subtitle(ax, label)
        for pos, control in enumerate(controls):
            for j, (scope, scope_label) in enumerate(scopes.items()):
                offset = (-0.12, 0.12)[j]
                color, marker = [(GATE, "o"), (ALTERNATE, "s")][j]
                paired = [
                    float(row[metric]) - float(index[scope, fold, seed, control][metric])
                    for (s, fold, seed, code), row in index.items() if s == scope and code == candidate
                ]
                ax.scatter([pos + offset] * len(paired), paired, s=13, color=color, marker=marker, alpha=0.34)
                ax.scatter(
                    pos + offset, mean(paired), s=54, color=color, marker=marker, edgecolor="white",
                    linewidth=0.6, label=scope_label if pos == 0 else None, zorder=3,
                )
        ax.axhline(0, color="#A7B5BE", linewidth=0.8, linestyle=(0, (3, 3)))
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        ax.set_xticks(list(range(len(controls))), control_labels)
        ax.set_xlim(-0.46, len(controls) - 0.54)
        ax.set_ylabel(f"{candidate_label} − comparator")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.13), frameon=False, fontsize=7.8, borderaxespad=0)
    fig.text(0.104, 0.041, "Small marks show matched fold × seed cells. Large marks show their means.", fontsize=7.5, color=MUTED)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    formal = sub.add_parser("formal")
    formal.add_argument("--output", type=Path, default=ROOT / "paper/figures/receipt-main-effects.pdf")
    dev = sub.add_parser("development")
    dev.add_argument("csv", type=Path, help="Public CSV with scope, fold, seed, arm, subset, ari and nmi")
    dev.add_argument("--candidate", required=True)
    dev.add_argument("--candidate-label", help="Name of the candidate in the axis labels")
    dev.add_argument("--controls", nargs="+", required=True)
    dev.add_argument("--control-labels", nargs="+", help="Comparator names in the order of --controls")
    dev.add_argument("--title", required=True)
    dev.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "formal":
        draw_export(formal_figure(), args.output)
    else:
        control_labels = args.control_labels or args.controls
        if len(control_labels) != len(args.controls):
            parser.error("--control-labels requires one name per comparator")
        fig = development_figure(
            args.csv, args.candidate, args.controls, args.title,
            candidate_label=args.candidate_label or args.candidate, control_labels=control_labels,
        )
        draw_export(fig, args.output)


if __name__ == "__main__":
    main()
