"""Verify RC-DEV-PRE against the 24 new and 108 historical integer tables.

Only the standard library is needed. Interval endpoints use published order
statistics. Regenerating the draws also needs the private group membership.
"""

import csv
from itertools import product
from math import comb
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_spatial_ab_counts as ab  # noqa: E402


CONTRASTS = (
    "P1-B1 P2-B2 P3-B3 P1-B4 P2-B5 P3-B6 P1-B7 P2-B8 P3-B9 "
    "U1-B1 U2-B2 U3-B3 P1-U1 P2-U2 P3-U3 P2-P1 P2-P3 U2-U1 U2-U3"
).split()
NEW = "P1 P2 P3 U1 U2 U3".split()
ARMS = NEW + [f"B{i}" for i in range(1, 10)]
COLUMNS = ("cross", "within_incomplete", "within_pore", "macro")


def read(name, keys):
    path = ab.DOCS / f"development_frozen_reference_{name}_20261212.csv"
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    indexed = {tuple(row[k] for k in keys): row for row in rows}
    assert len(indexed) == len(rows), name
    return indexed


def seeds(arm):
    return ("fixed",) if arm in NEW else ("17", "42", "101")


def verify_cells():
    keys = ("scope", "fold", "seed", "arm")
    cells = read("cells", keys)
    previous = ab.records("cells", keys)
    assert len(cells) == 24 and all(k[3] in NEW for k in cells)
    cells.update({k: v for k, v in previous.items() if k[3].startswith("B")})
    avg = read("averages", ("scope", "arm", "subset"))
    rates = read("rates", ("scope", "arm", "label"))
    assert [len(x) for x in (cells, avg, rates)] == [132, 60, 240]
    scores, summaries, rosters = {}, {}, {}
    for scope, arm in product(ab.SIZES, ARMS):
        details = {k: [] for k in ab.SUBSETS}
        pairs = {k: [] for k in ab.SUBSETS}
        rows = {k: [] for k in ab.LABELS}
        for seed in seeds(arm):
            totals = {k: [0] * 4 for k in ab.SUBSETS}
            classes = {k: [0] * 6 for k in ab.LABELS}
            for i, n in enumerate(ab.SIZES[scope], 1):
                row = cells[scope, f"fold{i}", seed, arm]
                matrix = {k: list(map(int, row[k].split())) for k in ab.LABELS}
                hits = list(map(int, row["near_hits"].split()))
                sizes = [sum(x) for x in matrix.values()]
                assert sum(sizes) == n and len(hits) == 8
                assert sizes == rosters.setdefault((scope, i), sizes)
                pore = matrix["气孔"]
                for label, x, hit in zip(ab.LABELS, matrix.values(), hits):
                    assert len(x) == 8 and min(x) >= 0 and 0 <= hit <= 5 * sum(x)
                    cross = sum(a*b for a, b in zip(x, pore))
                    counts = (sum(x), hit, ab.pairs(x), comb(sum(x), 2), cross, sum(x)*sum(pore))
                    classes[label] = [a+b for a, b in zip(classes[label], counts)]
                for subset in ab.SUBSETS:
                    ids = [j for j, label in enumerate(ab.LABELS)
                           if subset == "all" or label != "气孔"]
                    stats, counts = ab.metrics([matrix[ab.LABELS[j]] for j in ids], [hits[j] for j in ids])
                    for key, value in stats.items():
                        ab.check(row, f"{subset}_{key}", value)
                    scores[scope, subset, arm, seed, i] = stats["ari"]
                    details[subset].append(stats)
                    totals[subset] = [a+b for a, b in zip(totals[subset], counts)]
            for subset, counts in totals.items():
                a, b, c, d = counts
                pairs[subset].append((a / b, c / d))
            for label, (n, hits, joined, same, mixed, cross_n) in classes.items():
                row = rates[scope, arm, label]
                ab.check(row, "n", n)
                ab.check(row, "same_n", same)
                ab.check(row, "pore_n", cross_n if label != "气孔" else 0)
                rows[label].append((hits/(5*n), joined/same, mixed/cross_n))
            summaries[scope, arm, seed] = (
                rows["未焊透"][-1][2], rows["未焊透"][-1][1], rows["气孔"][-1][1],
                mean(rows[k][-1][2] for k in ab.LABELS if k != "气孔"),
            )
        for subset, stats in details.items():
            row = avg[scope, arm, subset]
            for key in ("ari", "nmi", "near_rate", "occupied"):
                ab.check(row, key, mean(s[key] for s in stats))
            ab.check(row, "largest_share", mean(s["largest"]/s["n"] for s in stats))
            for j, key in enumerate(("same_rate", "different_rate")):
                ab.check(row, key, mean(v[j] for v in pairs[subset]))
        for label, values in rows.items():
            row = rates[scope, arm, label]
            ab.check(row, "near", mean(r[0] for r in values))
            ab.check(row, "within", mean(r[1] for r in values))
            if label != "气孔":
                ab.check(row, "with_pore", mean(r[2] for r in values))
            else:
                assert row["with_pore"] == ""
    return scores, summaries


def verify_contrasts(scores, summaries):
    contrasts = read("contrasts", ("scope", "subset", "contrast"))
    pairs = read("pair_deltas", ("scope", "contrast", "control_seed"))
    intervals = read("resampling", ("subset", "contrast"))
    assert [len(x) for x in (contrasts, pairs, intervals)] == [76, 86, 38]
    differences = {}
    for scope, name in product(ab.SIZES, CONTRASTS):
        a, b = name.split("-")
        for seed in seeds(b):
            delta = [x-y for x, y in zip(summaries[scope, a, "fixed"], summaries[scope, b, seed])]
            differences[scope, name, seed] = delta
            for key, value in zip(COLUMNS, delta):
                ab.check(pairs[scope, name, seed], key, value)
        for subset in ab.SUBSETS:
            row = contrasts[scope, subset, name]
            deltas = []
            for seed in seeds(b):
                per_seed = [scores[scope, subset, a, "fixed", i] - scores[scope, subset, b, seed, i]
                            for i in range(1, len(ab.SIZES[scope])+1)]
                deltas.extend(per_seed)
                if seed != "fixed":
                    ab.check(row, "seed"+seed, mean(per_seed))
                else:
                    assert all(not row[f"seed{s}"] for s in ab.SEEDS)
            ab.check(row, "mean", mean(deltas))
            ab.check(row, "positive", sum(x > 0 for x in deltas))
            ab.check(row, "negative", sum(x < 0 for x in deltas))
            ab.check(row, "ties", deltas.count(0))
            if scope == "expanded":
                assert not row["lo"] and not row["hi"]
                continue
            q = intervals[subset, name]
            ranks = (37, 50, 51, 65, 1950, 1951)
            values = [float(q[f"rank{j}"]) for j in ranks]
            assert int(q["draws"]) == 2000 and values == sorted(values)
            assert 0 <= int(q["nonpositive"]) <= 2000
            for j, value in zip(ranks, values):
                assert (j <= int(q["nonpositive"])) == (value <= 0)
            ab.check(row, "lo", (values[1] + 39*values[2])/40)
            ab.check(row, "hi", (39*values[4] + values[5])/40)
    return contrasts, differences


def main():
    scores, summaries = verify_cells()
    contrasts, diffs = verify_contrasts(scores, summaries)
    criteria = read("criteria", ("contrast",))
    assert len(criteria) == 2
    print(f"Verified {len(scores)} ARIs and NMIs, 240 class rows, {len(contrasts)} contrasts, "
          f"{len(diffs)} pair-rate differences and 38 interval interpolations.")
    for name in ("P1-B1", "P2-B2"):
        x, y = [contrasts[k, "all", name] for k in ("threefold", "expanded")]
        ari = (min(float(x["mean"]), float(y["mean"])) >= .020 and float(x["lo"]) > 0
               and min(float(y[f"seed{s}"]) for s in ab.SEEDS) > 0)
        small, large = [[diffs[k, name, str(s)] for s in ab.SEEDS] for k in ("threefold", "expanded")]
        cross = (mean(v[0] for v in small) <= .05 and mean(v[0] for v in large) <= -.05
                 and max(v[0] for v in large) < 0)
        retained = all(mean(v[i] for v in group) >= -.05 for group in (small, large) for i in (1, 2))
        macro = all(mean(v[3] for v in group) <= 0 for group in (small, large))
        expected = dict(ari=ari, cross=cross, retention=retained, macro=macro,
                        joint=ari and cross and retained and macro)
        for field, result in expected.items():
            assert criteria[name,][field] == str(result)
        print(name, expected)


if __name__ == "__main__":
    main()
