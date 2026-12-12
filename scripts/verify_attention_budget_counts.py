"""Independently reconstruct the preregistered RC-DEV-BUDGET comparisons.

The integer tables suffice for point estimates. Published order statistics
allow interpolation checks, not recovery of private query-group memberships.
Loss means can be checked across fixed views. Individual projections stay local.
"""

import csv
from itertools import product
import json
from math import comb, isfinite
from pathlib import Path
import re
from statistics import mean, stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_spatial_ab_counts as ab  # noqa: E402


ARMS = [f"{m}{t}{f}" for m, t, f in product("NZ", (128, 512), "DRF")]
COLUMNS = ("cross", "within_incomplete", "within_pore", "macro")
CONTROL = dict(zip("N128D N128R N128F Z128D Z128R Z128F".split(), "B1 B2 B3 B4 B5 B6".split()))
SEEDS = tuple(map(str, ab.SEEDS))


def read(name, keys):
    path = ab.DOCS / f"development_attention_budget_{name}_20261212.csv"
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    indexed = {tuple(row[k] for k in keys): row for row in rows}
    assert len(indexed) == len(rows), name
    return indexed


def verify_formal():
    """Recompute seed sensitivity solely from published RC-M01 scores."""
    results = json.loads((ab.DOCS / "receipt_main_results_20261204.json").read_text(encoding="utf8"))
    stats = read("formal", ("size",))
    assert set(stats) == {("1104",), ("2208",), ("4416",)}
    for (n,), row in stats.items():
        cells = [x for x in results["cells"] if x["fit"] == "common"
                 and x["metric"] == "defect_ari" and x["size"] == int(n)]
        a = {x["seed"]: x["spatial"] - x["baseline"] for x in cells}
        assert len(cells) == 3 and set(a) == set(ab.SEEDS)
        ab.check(row, "updates", 276)
        ab.check(row, "batch_size", 16)
        ab.check(row, "uses_per_image", 276 * 16 / int(n))
        for key in ("baseline", "spatial"):
            ab.check(row, key, mean(x[key] for x in cells))
        ab.check(row, "delta", mean(a.values()))
        ab.check(row, "sd", stdev(a.values()))
        for seed, delta in a.items():
            ab.check(row, f"delta_{seed}", delta)
            ab.check(row, f"omit_{seed}", mean(x for s, x in a.items() if s != seed))


def verify_training():
    traces = read("training", ("scope", "fold", "seed", "model"))
    assert len(traces) == 24
    for scope, fold, seed, model in traces:
        row = traces[scope, fold, seed, model]
        i = int(fold[4:]) - 1
        assert seed in SEEDS and model in ("N", "Z") and fold == f"fold{i+1}" and i >= 0
        n = {"threefold": 1024, "expanded": 619}[scope]
        ab.check(row, "train_n", n)
        ab.check(row, "query_n", ab.SIZES[scope][i])
        ab.check(row, "anchor_n", {"threefold": (280, 277, 273), "expanded": (192,)}[scope][i])
        for step in (128, 512):
            q, r = divmod(step * 16, n)
            expected = f"{q}x{n-r}" + (f" {q+1}x{r}" if r else "")
            assert row[f"exposures{step}"] == expected
            for role in ("anchor", "query"):
                key = f"{role}{step}"
                views = [float(row[f"{key}_view{j}"]) for j in (1, 2)]
                assert all(isfinite(x) and x >= 0 for x in views)
                ab.check(row, key, mean(views))
        for step in range(32, 513, 32):
            loss = float(row[f"mean_through_{step}_last32"])
            assert isfinite(loss) and loss >= 0


def verify_cells():
    keys = ("scope", "fold", "seed", "arm")
    cells = read("cells", keys)
    previous = ab.records("cells", keys)
    for (scope, fold, seed, arm), x in cells.items():
        if arm in CONTROL:
            old = previous[scope, fold, seed, CONTROL[arm]]
            assert x == dict(old, arm=arm)
    avg = read("averages", ("scope", "arm", "subset"))
    rates = read("rates", ("scope", "arm", "label"))
    assert [len(x) for x in (cells, avg, rates)] == [144, 48, 192]
    scores, summaries, rosters = {}, {}, {}
    for scope, arm in product(ab.SIZES, ARMS):
        details = {k: [] for k in ab.SUBSETS}
        pairs = {k: [] for k in ab.SUBSETS}
        rows = {k: [] for k in ab.LABELS}
        for seed in SEEDS:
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


def names():
    for f in "DRF":
        a, b, c, d = (m + f for m in ("Z512", "N512", "Z128", "N128"))
        yield from (f"({a}-{b})-({c}-{d})", f"{a}-{c}", f"{b}-{d}", f"{a}-{b}", f"{c}-{d}")
    for model, step, other in product("NZ", (128, 512), "DF"):
        yield f"{model}{step}R-{model}{step}{other}"


def verify_contrasts(ari):
    contrasts = read("contrasts", ("scope", "subset", "contrast"))
    intervals = read("resampling", ("subset", "contrast"))
    assert set(contrasts) == set(product(ab.SIZES, ab.SUBSETS, names()))
    assert set(intervals) == set(product(ab.SUBSETS, names()))
    for (scope, key, name), row in contrasts.items():
        terms = re.findall(r"[NZ](?:128|512)[DRF]", name)
        differences = []
        for seed in SEEDS:
            per_seed = []
            for i in range(1, len(ab.SIZES[scope]) + 1):
                x = [ari[scope, key, t, seed, i] for t in terms]
                delta = x[0] - x[1]
                if len(x) == 4:
                    delta -= x[2] - x[3]
                per_seed.append(delta)
            ab.check(row, f"seed{seed}", mean(per_seed))
            differences.extend(per_seed)
        ab.check(row, "mean", mean(differences))
        ab.check(row, "positive", sum(d > 0 for d in differences))
        ab.check(row, "negative", sum(d < 0 for d in differences))
        ab.check(row, "ties", differences.count(0))
        if scope == "expanded":
            assert not row["lo"] and not row["hi"]
            continue
        item = intervals[key, name]
        assert int(item["draws"]) == 2000
        assert 0 <= int(item["nonpositive"]) <= 2000
        ranks = [37, 50, 51, 65, 1950, 1951]
        positions = [float(item[f"rank{n}"]) for n in ranks]
        assert positions == sorted(positions)
        for n, value in zip(ranks, positions):
            assert (n <= int(item["nonpositive"])) == (value <= 0)
        ab.check(row, "lo", (positions[1] + 39 * positions[2]) / 40)
        ab.check(row, "hi", (39 * positions[4] + positions[5]) / 40)
    return contrasts


def verify_pairs(summaries):
    table = read("pair_deltas", ("scope", "contrast", "seed"))
    assert len(table) == 16
    differences = {}
    for scope, control in product(ab.SIZES, ("N512R", "Z128R")):
        name = "Z512R-" + control
        deltas = []
        for seed in SEEDS:
            a, b = summaries[scope, "Z512R", seed], summaries[scope, control, seed]
            delta = [x-y for x, y in zip(a, b)]
            deltas.append(delta)
            for k, v in zip(COLUMNS, delta):
                ab.check(table[scope, name, seed], k, v)
        for k, values in zip(COLUMNS, zip(*deltas)):
            ab.check(table[scope, name, "mean"], k, mean(values))
        differences[scope, name] = deltas
    return differences


def verify_decision(contrasts, pairs):
    gate = "Z512R-N512R"
    effect = "(Z512R-N512R)-(Z128R-N128R)"
    small, large = [pairs[k, gate] for k in ("threefold", "expanded")]

    def minimum(name):
        return min(float(contrasts[g, "all", name]["mean"]) for g in ab.SIZES)

    def direction(name):
        x, y = [contrasts[k, "all", name] for k in ("threefold", "expanded")]
        return minimum(name) > 0 and float(x["lo"]) > 0 and min(float(y[f"seed{s}"]) for s in SEEDS) > 0

    expected = dict(
        interaction=direction(effect),
        gate_model_gained=minimum("Z512R-Z128R") > 0,
        long_gate_ari=direction(gate) and minimum(gate) >= .020,
        cross=(mean(v[0] for v in small) <= .05 and mean(v[0] for v in large) <= -.05
               and max(v[0] for v in large) < 0),
        retention=all(mean(v[i] for v in d) >= -.05 for d in (small, large) for i in (1, 2)),
        macro=all(mean(v[3] for v in d) <= 0 for d in (small, large)),
    )
    expected["budget_signal"] = expected["interaction"] and expected["gate_model_gained"]
    expected["joint"] = all(expected.values())
    registered = read("criteria", ("criterion",))
    assert {k[0]: int(v["passed"]) for k, v in registered.items()} == expected
    return expected


if __name__ == "__main__":
    verify_formal()
    verify_training()
    scores, summary = verify_cells()
    results = verify_contrasts(scores)
    decisions = verify_decision(results, verify_pairs(summary))
    print(f"Verified {len(scores)} ARIs and NMIs, 72 previous cells, {len(results)} contrasts, "
          "46 intervals, 16 pair-rate rows, 24 training summaries and 3 formal sizes.")
    print(decisions)
