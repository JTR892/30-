"""Rebuild the descriptive W3 review from the published Table 9 and 10 counts.

A row of training seeds is the unit of comparison. These arithmetic contrasts
use already scored development images and are not new confirmatory tests.
"""

from collections import Counter
import csv
from itertools import product
import json
from math import comb, isfinite
from statistics import mean
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_attention_seeds_counts import individual, records as seed_records
from verify_kernel_scale_counts import ARMS, DOCS, LABELS, REPEATS, SIZES, check, records
sys.path.insert(0, str(DOCS.parent / "src"))
from weldstudy.attention_review import batch_companions


SCOPE = {"threefold": "三折", "expanded": "扩大单组"}
MODELS = {"7×7": ("B", "U", "V"), "3×3": ("C", "X", "Y")}
SCALES = {"128": "128×192", "256": "256×384"}
REPORT = DOCS / "ATTENTION_LEARNING_REVIEW_2026-12-13.md"


def scores():
    """Rebuild fold-equal ARI and hit rates. Also check the four shared readouts."""
    cells = records("cells", "scope fold pair arm", 1792)
    earlier = seed_records("cells", "scope fold pair arm", 2048)
    means = records("averages", "scope arm subset", 56)
    shared = {"A256": "N4", "B256": "Z4", "U256": "C4", "V256": "S4"}
    margins, values = {}, {}
    for sc, arm in product(SIZES, ARMS):
        rows = []
        for r in REPEATS:
            result, _ = individual(sc, arm, r, cells, margins)
            rows.append((result["all"]["ari"], result["all"]["near_rate"]))
            if arm in shared:
                for i in range(1, len(SIZES[sc]) + 1):
                    task = (sc, f"fold{i}", str(r))
                    prev = earlier[task + (shared[arm],)]
                    now = cells[task + (arm,)]
                    assert all(now[k] == prev[k] for k in (*LABELS, "near_hits"))
        values[sc, arm] = np.array(rows)
        for pos, field in enumerate(("ari", "near_rate")):
            check(means[sc, arm, "all"], field, values[sc, arm][:, pos].mean())

    # Aggregate class margins can be checked publicly. Identity needs the private manifests.
    rc = json.loads((DOCS / "receipt_main_results_20261204.json").read_text(encoding="utf8"))
    counts = rc["reference_counts"]["train_4416"]
    assert tuple(map(sum, zip(*margins.values()))) == tuple(counts[k] for k in LABELS)
    return values


def contrast(model, constant, displaced, baseline):
    """Differences in [ARI, five-neighbor same-class rate] for each paired seed."""
    return model - baseline, constant - baseline, model - constant, model - displaced


def changes(values):
    published = records("contrasts", "scope subset contrast", 112)
    for size, scope in product(SCALES, SCOPE):
        arms = {c: values[scope, c + size] for c in "ABCUVXY"}
        for key in ("BA", "BU", "BV", "CA", "CX", "CY", "CB"):
            row = published[scope, "all", key + size]
            delta = arms[key[0]] - arms[key[1]]
            for r, diff in zip(REPEATS, delta[:, 0]):
                check(row, f"pair{r}", diff)
        for kernel, (m, u, v) in MODELS.items():
            yield size, scope, kernel, contrast(arms[m], arms[u], arms[v], arms["A"])


def tables(values):
    """Format all rows, including both resolutions and both development scopes."""
    ari, near, scale = [], [], []
    for h, sc, kernel, diff in changes(values):
        head = f"| {SCALES[h]} | {SCOPE[sc]} | {kernel} | "
        ari.append(head + " | ".join(f"{d[:, 0].mean():+.5f}" for d in diff) + " |")
        near.append(head + " | ".join(f"{d[:, 1].mean()*100:+.3f}" for d in diff) + " | "
                    + " | ".join(str(int(((d > 1e-12).all(axis=1)).sum())) for d in diff) + " |")
    for h, sc in product(SCALES, SCOPE):
        b, c, u, x = (values[sc, m + h][:, 0] for m in "BCUX")
        terms = (c - b, x - u, (c - x) - (b - u))
        scale.append(f"| {SCALES[h]} | {SCOPE[sc]} | "
                     + " | ".join(f"{v.mean():+.5f}" for v in terms) + " |")
    return tuple("\n".join(rows) for rows in (ari, near, scale))


def review_counts(name, keys, expected):
    path = DOCS / f"development_attention_review_{name}_20261213.csv"
    with path.open(encoding="utf8", newline="") as file:
        rows = list(csv.DictReader(file))
    indexed = {tuple(r[k] for k in keys.split()): r for r in rows}
    assert len(indexed) == len(rows) == expected
    return indexed


def pair_counts(matrix):
    """Return total pairs, co-clustered pairs and agreements with reference rows."""
    total = comb(sum(map(sum, matrix)), 2)
    same = sum(comb(sum(row), 2) for row in matrix)
    joined = sum(comb(sum(col), 2) for col in zip(*matrix))
    together = sum(comb(x, 2) for row in matrix for x in row)
    apart = total - same - joined + together
    return total, joined, together + apart


def pair_directions(before, after, changed):
    """Break binary relation changes down into moves towards and away from the reference."""
    n, a, old = pair_counts(before)
    m, b, new = pair_counts(after)
    assert n == m and list(map(sum, before)) == list(map(sum, after))
    assert abs(a-b) <= changed <= min(a+b, 2*n-a-b)
    assert (a+b-changed) % 2 == 0
    # A changed binary relation either gains or loses one agreement.
    towards = (changed + new - old) // 2
    away = changed - towards
    assert towards - away == new - old
    assert 0 <= towards <= min(n-old, new)
    assert 0 <= away <= min(old, n-new)
    return towards, away


def movement_tables():
    """Audit the private-to-public boundary using only per-task aggregate numerators."""
    weights = review_counts("weights", "scope fold pair model", 256)
    geometry = review_counts("geometry", "scope fold pair model height control", 1024)
    cells = records("cells", "scope fold pair arm", 1792)
    traces = records("training", "scope fold pair model", 384)
    movement, kernels, directions = [], [], []
    for h, sc, name in product(SCALES, SCOPE, MODELS):
        m, constant, shifted = MODELS[name]
        relative = []
        sides = {constant: [], shifted: []}
        for r, i in product(REPEATS, range(len(SIZES[sc]))):
            task = (sc, f"fold{i + 1}", str(r))
            n = SIZES[sc][i]
            w = weights[task + (m,)]
            initial, change = float(w["initial_l2"]), float(w["change_l2"])
            assert isfinite(initial) and initial > 0 and isfinite(change) and change > 0
            if m == "C":
                assert abs(float(traces[task + (m,)]["kernel_change"]) - change) < 2e-6
            relative.append(change / initial)
            for c in sides:
                row = geometry[task + (m, h, c)]
                changed, replaced = int(row["changed_pairs"]), int(row["replaced_neighbors"])
                angle = float(row["angle_sum_deg"]) / n
                assert int(row["n"]) == n and 0 <= angle <= 180
                assert 0 <= replaced <= 5*n and 0 <= changed <= comb(n, 2)
                # Changed slots bound the net change of hits in either direction.
                hits, ref = (map(int, cells[task + (a+h,)]["near_hits"].split()) for a in (m, c))
                assert sum(abs(a-b) for a, b in zip(hits, ref)) <= replaced
                matrices = []
                for a in (c, m):
                    item = cells[task + (a+h,)]
                    matrices.append([list(map(int, item[label].split())) for label in LABELS])
                towards, away = pair_directions(*matrices, changed)
                factor = 100 / comb(n, 2)
                sides[c].append((angle, 100 * replaced / (5*n), changed * factor,
                                 towards * factor, away * factor, (towards - away) * factor))
        if h == "128":
            kernels.append(f"| {SCOPE[sc]} | {name} | {len(relative)} | {mean(relative):.4f} "
                           f"| {min(relative):.4f} | {max(relative):.4f} |")
        header = f"| {SCALES[h]} | {SCOPE[sc]} | {name} | "
        means = [list(map(mean, zip(*rows))) for rows in sides.values()]
        terms = [f"{v:.3f}" for avg in means for v in avg[:3]]
        movement.append(header + " | ".join(terms) + " |")
        rates = [fmt.format(v) for avg in means
                 for fmt, v in zip(("{:.3f}", "{:.3f}", "{:+.3f}"), avg[3:])]
        directions.append(header + " | ".join(rates) + " |")
    return "\n".join(kernels), "\n".join(movement), "\n".join(directions)


def main():
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    assert Counter(batch_companions(1024, 128, 16)) == {15: 1024}
    assert Counter(batch_companions(619, 128, 16)) == {25: 158, 26: 450, 30: 11}
    blocks = (*tables(scores()), *movement_tables())
    article = REPORT.read_text(encoding="utf8")
    for block in blocks:
        if article.count(block) != 1:
            raise ValueError("Review table differs from the reconstructed rows:\n" + block)
        print(block, end="\n\n")
    print("Verified 1,792 cells, 512 shared cells, 256 trained gate endpoints, 1,024 readout summaries and 40 review rows.")


if __name__ == "__main__":
    main()
