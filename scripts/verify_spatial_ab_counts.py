"""Reconstruct RC-DEV-AB from public integer tables, without images or model files.

Quantile interpolation uses the released order statistics. Regenerating draws
requires the private group membership of queries, which is not in these tables.
"""

import csv
from itertools import product
from math import comb, isclose, log
from pathlib import Path
import re
from statistics import mean


DOCS = Path(__file__).resolve().parents[1] / "docs"
LABELS = ("内凹", "咬边", "成形不良", "未焊透", "未熔合", "气孔", "焊瘤", "裂纹")
SIZES = {"threefold": (51, 71, 70), "expanded": (1011,)}
SEEDS = (17, 42, 101)
ARMS = tuple(f"{a}{i}" for a, n in [("A", 7), ("B", 9)] for i in range(1, n + 1))
SUBSETS = ("all", "nonpore")


def records(name, fields):
    path = DOCS / f"development_spatial_ab_{name}_20261212.csv"
    with path.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_key = {tuple(r[f] for f in fields): r for r in rows}
    assert len(by_key) == len(rows), name
    return by_key


def check(row, field, value):
    if not isclose(float(row[field]), value, rel_tol=0, abs_tol=2e-13):
        raise ValueError(f"{field} should be {value} in {row}")


def pairs(values):
    return sum(comb(v, 2) for v in values)


def entropy(counts, n):
    return -sum((x / n) * log(x / n) for x in counts if x)


def metrics(matrix, hits):
    rows = list(map(sum, matrix))
    cols = list(map(sum, zip(*matrix)))
    n = sum(rows)
    total, same, joined = comb(n, 2), pairs(rows), pairs(cols)
    overlap = sum(pairs(row) for row in matrix)
    expected = same * joined / total
    ari = (overlap - expected) / ((same + joined) / 2 - expected)
    mi = sum(v / n * log(n * v / (rows[i] * cols[j]))
             for i, row in enumerate(matrix) for j, v in enumerate(row) if v)
    nmi = 2 * mi / (entropy(rows, n) + entropy(cols, n))
    result = dict(n=n, ari=ari, nmi=nmi, occupied=sum(x > 0 for x in cols),
                  largest=max(cols), near_rate=sum(hits) / (5 * n))
    return result, (overlap, same, joined - overlap, total - same)


def pooled(values, numerator, denominator):
    # Only form pairs within folds, then combine counts within each seed.
    return mean(sum(row[numerator] for row in values[seed]) /
                sum(row[denominator] for row in values[seed]) for seed in SEEDS)


def verify_cells(cells, averages, rates):
    ari = {}
    for scope, arm in product(SIZES, ARMS):
        counts = {label: {s: [] for s in SEEDS} for label in LABELS}
        overall = {key: {s: [] for s in SEEDS} for key in SUBSETS}
        details = {key: [] for key in SUBSETS}
        for seed, (i, size) in product(SEEDS, enumerate(SIZES[scope], 1)):
            row = cells[scope, f"fold{i}", str(seed), arm]
            by_class = {k: list(map(int, row[k].split())) for k in LABELS}
            hits = list(map(int, row["near_hits"].split()))
            assert len(hits) == len(LABELS)
            pore = by_class["气孔"]
            for label, hit in zip(LABELS, hits):
                xs = by_class[label]
                n = sum(xs)
                assert len(xs) == 8 and min(xs) >= 0 and 0 <= hit <= 5 * n
                counts[label][seed].append((n, hit, pairs(xs), comb(n, 2),
                                            sum(a * b for a, b in zip(xs, pore)), n * sum(pore)))
            for key in SUBSETS:
                ids = [i for i, k in enumerate(LABELS) if key == "all" or k != "气孔"]
                m, sums = metrics([by_class[LABELS[i]] for i in ids], [hits[i] for i in ids])
                for field, value in m.items():
                    check(row, f"{key}_{field}", value)
                if key == "all":
                    assert m["n"] == size
                details[key].append(m)
                overall[key][seed].append(sums)
                ari[scope, key, arm, seed, i] = m["ari"]
        for key, values in details.items():
            row = averages[scope, arm, key]
            for field in ("ari", "nmi", "near_rate", "occupied"):
                check(row, field, mean(v[field] for v in values))
            check(row, "largest_share", mean(v["largest"] / v["n"] for v in values))
            check(row, "same_rate", pooled(overall[key], 0, 1))
            check(row, "different_rate", pooled(overall[key], 2, 3))
        for label, values in counts.items():
            row = rates[scope, arm, label]
            for rows in values.values():
                check(row, "n", sum(v[0] for v in rows))
                check(row, "same_n", sum(v[3] for v in rows))
                check(row, "pore_n", sum(v[5] for v in rows) if label != "气孔" else 0)
            check(row, "near", pooled(values, 1, 0) / 5)
            check(row, "within", pooled(values, 2, 3))
            if label != "气孔":
                check(row, "with_pore", pooled(values, 4, 5))
            else:
                assert not row["with_pore"]
    return ari


def verify_contrasts(ari, contrasts, intervals):
    for (scope, key, name), row in contrasts.items():
        terms = re.findall(r"[AB][1-9]", name)
        differences = []
        for seed in SEEDS:
            per_seed = []
            for i in range(1, len(SIZES[scope]) + 1):
                x = [ari[scope, key, t, seed, i] for t in terms]
                delta = x[0] - x[1]
                if len(x) == 4:
                    delta -= x[2] - x[3]
                per_seed.append(delta)
            check(row, f"seed{seed}", mean(per_seed))
            differences.extend(per_seed)
        check(row, "mean", mean(differences))
        check(row, "positive", sum(d > 0 for d in differences))
        check(row, "negative", sum(d < 0 for d in differences))
        check(row, "ties", differences.count(0))
        if scope == "expanded":
            assert not row["lo"] and not row["hi"]
            continue
        item = intervals[key, name]
        assert int(item["draws"]) == 2000
        ranks = [37, 50, 51, 65, 1950, 1951]
        positions = [float(item[f"rank{n}"]) for n in ranks]
        assert positions == sorted(positions)
        for n, value in zip(ranks, positions):
            assert (n <= int(item["nonpositive"])) == (value <= 0)
        check(row, "lo", (positions[1] + 39 * positions[2]) / 40)
        check(row, "hi", (39 * positions[4] + positions[5]) / 40)


def main():
    cells = records("cells", ("scope", "fold", "seed", "arm"))
    avg = records("averages", ("scope", "arm", "subset"))
    rates = records("rates", ("scope", "arm", "label"))
    contrasts = records("contrasts", ("scope", "subset", "contrast"))
    intervals = records("resampling", ("subset", "contrast"))
    assert tuple(map(len, [cells, avg, rates, contrasts, intervals])) == (192, 64, 256, 88, 44)
    ari = verify_cells(cells, avg, rates)
    verify_contrasts(ari, contrasts, intervals)

    def direction(name):
        small = contrasts["threefold", "all", name]
        large = contrasts["expanded", "all", name]
        return (min(float(small["mean"]), float(small["lo"]), float(large["mean"])) > 0
                and all(float(large[f"seed{s}"]) > 0 for s in SEEDS))

    retained = all(float(rates[g, "A1", c]["within"]) - float(rates[g, "A2", c]["within"]) >= -0.05
                   for g, c in product(SIZES, ("气孔", "未焊透")))
    a = direction("A1-A2") and direction("A1-A3") and retained
    b = direction("(B5-B4)-(B2-B1)") and direction("B5-B2")
    print(f"Verified {len(ari)} ARIs and NMIs, {len(rates)} class rows, {len(contrasts)} contrasts, "
          f"{len(intervals)} interpolations. Direction criteria A={a}, B={b}.")


if __name__ == "__main__":
    main()
