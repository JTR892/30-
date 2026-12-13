"""Recompute the LEARN contrasts and LOOK summaries from public aggregates.

Run with NumPy. Seed uncertainty is conditional on the development images.
For query-group resampling only the interpolation can be checked publicly.
Full spatial support and image-level changes require the private inputs.
"""
import csv
from itertools import product
from math import comb, isfinite
from pathlib import Path
from statistics import mean, stdev
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_spatial_ab_counts import LABELS, SUBSETS, SIZES, check
from verify_attention_seeds_counts import individual
from verify_kernel_scale_counts import records as previous


DOCS = Path(__file__).resolve().parents[1] / "docs"
REPEATS = range(1, 33)

ARMS = "ABFR"
PAIRS = {pair: tuple(pair) for pair in ("BF", "BR", "RF", "FA", "BA")}


def records(tag, fields, size):
    with (DOCS / f"development_gate_learning_{tag}_20261214.csv").open(
            encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    idx = {tuple(r[k] for k in fields.split()): r for r in rows}
    assert len(idx) == size == len(rows), tag
    return idx


def rebuild():
    cells = records("cells", "scope fold pair arm", 512)
    averages = records("averages", "scope arm subset", 16)
    rates = records("rates", "scope arm label", 64)
    history = previous("cells", "scope fold pair arm", 1792)
    mapping = {"A": "A128", "B": "B128"}
    for (scope, fold, pair, arm), item in cells.items():
        if arm in mapping:
            prior = history[scope, fold, pair, mapping[arm]]
            assert all(item[k] == prior[k] for k in (*LABELS, "near_hits"))
    ari, outcomes, populations = {}, {}, {}
    for scope, arm in product(SIZES, ARMS):
        rows = [individual(scope, arm, r, cells, populations) for r in REPEATS]
        for subset in SUBSETS:
            scores = [v[subset] for v, _ in rows]
            for k in scores[0]:
                check(averages[scope, arm, subset], k, mean(s[k] for s in scores))
            ari[scope, subset, arm] = np.array([s["ari"] for s in scores])
        for label in LABELS:
            record = rates[scope, arm, label]
            counts = [v[label] for _, v in rows]
            for n, hits, same, tot, cross, mixed in counts:
                check(record, "n", n)
                check(record, "same_n", tot)
                check(record, "pore_n", mixed if label != "气孔" else 0)
            check(record, "near", mean(v[1] / (5*v[0]) for v in counts))
            check(record, "within", mean(v[2] / v[3] for v in counts))
            if label != "气孔":
                check(record, "with_pore", mean(v[4] / v[5] for v in counts))
            else:
                assert not record["with_pore"]

        def endpoints(c):
            cross = [v[4]/v[5] for k, v in c.items() if k != "气孔"]
            inc, pore = c["未焊透"], c["气孔"]
            return inc[4]/inc[5], inc[2]/inc[3], pore[2]/pore[3], mean(cross)
        outcomes[scope, arm] = np.array([endpoints(c) for _, c in rows])
    return ari, outcomes


def compare(ari):
    rows = records("contrasts", "scope subset contrast", 20)
    order = records("resampling", "subset contrast", 10)
    draws = np.random.Generator(np.random.PCG64(20261213)).integers(0, 32, (20_000, 32))
    weights = np.zeros((20_000, 32), dtype=np.int64)
    np.add.at(weights, (np.arange(20_000)[:, None], draws), 1)
    results = {}
    for scope, subset in product(SIZES, SUBSETS):
        values = {k: ari[scope, subset, k] for k in ARMS}
        for k, (a, b) in PAIRS.items():
            values[k] = values[a] - values[b]
        for first, second, total in [("BR", "RF", "BF"), ("BF", "FA", "BA")]:
            np.testing.assert_allclose(values[first]+values[second], values[total], atol=1.e-12, rtol=0)
        for key in PAIRS:
            r = rows[scope, subset, key]
            x = values[key]
            for i, v in enumerate(x, 1):
                check(r, "pair" + str(i), v)
            wins, losses = int(sum(x > 1.e-12)), int(sum(x < -1.e-12))
            boot = np.sort((weights * x).sum(1) / 32)
            lo = boot[499]*.025 + boot[500]*.975
            hi = boot[19499]*.975 + boot[19500]*.025
            valid = dict(mean=mean(x), sd=stdev(x), wins=wins, losses=losses,
                         ties=32-wins-losses, seed_lo=lo, seed_hi=hi)
            if scope == "threefold":
                item = order[subset, key]
                a, b, c, d = (float(item[z]) for z in ("r50", "r51", "r1950", "r1951"))
                assert -4 <= a <= b <= c <= d <= 4
                valid.update(group_lo=.025*a+.975*b, group_hi=.975*c+.025*d)
            else:
                assert not r["group_lo"] and not r["group_hi"]
            if key == "BF" and subset == "all":
                valid["p_win"] = 1 - sum(comb(32, j) for j in range(wins)) / 2**32
            else:
                assert not r["p_win"]
            for k, value in valid.items():
                check(r, k, value)
            if subset == "all":
                results[scope, key] = valid
    return results


def conclusions(stats, outcomes):
    report = records("decision", "contrast", 1)["BF",]
    p = max(stats[s, "BF"]["p_win"] for s in SIZES)
    check(report, "p_joint", p)
    flags = dict(means_positive=all(stats[s, "BF"]["mean"] > 0 for s in SIZES),
                 seed_bounds_positive=all(stats[s, "BF"]["seed_lo"] > 0 for s in SIZES),
                 group_bound_positive=stats["threefold", "BF"]["group_lo"] > 0,
                 win_pass=p <= .05)
    flags["replicated"] = all(flags.values())
    for key, ok in flags.items():
        check(report, key, int(ok))
    rows = records("pair_deltas", "scope contrast pair", 330)
    old = previous("pair_deltas", "scope contrast pair", 396)
    for k, (a, b) in PAIRS.items():
        for scope in SIZES:
            x = outcomes[scope, a]-outcomes[scope, b]
            for rep, rates in zip([*REPEATS, "mean"], [*x, x.mean(0)], strict=True):
                for key, v in zip(("cross", "within_incomplete", "within_pore", "macro"), rates, strict=True):
                    check(rows[scope, k, str(rep)], key, v)
                    if k == "BA":
                        check(old[scope, "BA128", str(rep)], key, v)
    return flags["replicated"]


def check_training():
    key = "scope fold pair model"
    traces = records("training", key, 384)
    old = previous("training", key, 384)
    for scope, sizes in SIZES.items():
        for i, rep, arm in product(range(1, len(sizes)+1), REPEATS, "ABF"):
            idx = scope, f"fold{i}", str(rep), arm
            row = traces[idx]
            check(row, "n", 619 if scope == "expanded" else 1024)
            check(row, "updates", 128)
            check(row, "new_updates", 128 if arm == "F" else 0)
            for field in ["mean128", "first32", "steps97_128"]:
                assert isfinite(float(row[field])) and float(row[field]) >= 0
                if arm != "F":
                    check(row, field, float(old[idx][field]))
            if arm == "F":
                check(row, "kernel_change", 0)
            else:
                assert row["kernel_change"] == old[idx]["kernel_change"]
    assert sum(int(row["new_updates"]) for row in traces.values()) == 16384


def check_geometry():
    rows = records("geometry", "scope fold", 4)
    sums = {}
    for scope, sizes in SIZES.items():
        totals = dict(comparable=0, raster=0, separate=0)
        for i, n in enumerate(sizes, 1):
            r = rows[scope, f"fold{i}"]
            check(r, "n", n)
            check(r, "tiles", n*24)
            total = int(r["comparable"])
            assert 1 < int(r["raster"]) <= total <= n
            assert 0 <= int(r["overlap"]) <= int(r["overlap_any"]) <= total
            check(r, "separate", total-int(r["overlap_any"]))
            assert 0 <= int(r["multiple"]) <= total
            for k in ["gate", "tile"]:
                assert 0 <= int(r["same_"+k]) <= total
                assert 0 <= int(r[f"same_{k}_raster"]) <= int(r["raster"])
            assert 0 <= int(r["all_zero"])*24 <= int(r["zero"]) <= n*24
            assert 0 <= float(r["l1_gap"]) <= 2 * 128 * 192 * 2**-24
            assert 0 <= float(r["mean_dose"]) <= 128*192
            for key in totals:
                totals[key] += int(r[key])
        sums[scope] = totals
    return sums


def check_look():
    totals = check_geometry()
    seed = records("look_streams", "scope metric arm pair", 896)
    summary = records("look", "scope metric arm stat", 96)
    subset = records("look_subsets", "scope subset metric arm", 336)
    rates = records("rates", "scope arm label", 64)
    draws = np.random.default_rng(20261213).integers(32, size=(20_000, 32))
    for scope, metric in product(SIZES, ("gate", "relative", "angle", "switch")):
        arms = "BFR" if metric in ("gate", "relative") else "ABFR"
        n = totals[scope]["comparable"]
        measurements = {}
        for arm in arms:
            rows = [seed[scope, metric, arm, str(i)] for i in REPEATS]
            for r in rows:
                check(r, "n", n)
                check(r, "raw", float(r["box"])-float(r["opposite"]))
                check(r, "adjusted", float(r["raw"])-float(r["prior"]))
            for stat in ("raw", "adjusted"):
                measurements[arm, stat] = np.array([float(r[stat]) for r in rows])
            group = {k: subset[scope, k, metric, arm]
                     for k in ("continuous", "raster", "separate", "nonpore", *LABELS)}
            for k, row in group.items():
                size = int(row["n"])
                if k in LABELS:
                    assert 0 <= size <= int(rates[scope, arm, k]["n"])
                if size:
                    check(row, "raw", float(row["box"])-float(row["opposite"]))
                    check(row, "adjusted", float(row["raw"])-float(row["prior"]))
            for key, value in totals[scope].items():
                check(group["continuous" if key == "comparable" else key], "n", value)
            for key in ["continuous", "nonpore"]:
                labels = [label for label in LABELS if key == "continuous" or label != "气孔"]
                pieces = [group[label] for label in labels if int(group[label]["n"])]
                size = sum(int(r["n"]) for r in pieces)
                check(group[key], "n", size)
                for field in ["box", "opposite", "raw", "prior", "adjusted"]:
                    value = sum(float(r[field])*int(r["n"]) for r in pieces) / size
                    check(group[key], field, value)
                    if scope == "expanded" and key == "continuous":
                        check(group[key], field, mean(float(r[field]) for r in rows))
        codes = [*arms, "BF", "BR"] + (["BA"] if "A" in arms else [])
        for code, stat in product(codes, ("raw", "adjusted")):
            r = summary[scope, metric, code, stat]
            x = measurements[code[0], stat].copy()
            if len(code) == 2:
                x -= measurements[code[1], stat]
            boot = np.sort(np.mean(x[draws], axis=1))
            pos, neg = int(sum(x > 1.e-12)), int(sum(x < -1.e-12))
            for key, val in dict(n=n, mean=mean(x), positive=pos, negative=neg,
                                 ties=32-pos-neg, seed_lo=boot[499]*.025+boot[500]*.975,
                                 seed_hi=boot[19499]*.975+boot[19500]*.025).items():
                check(r, key, val)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run verification with assertions enabled")
    check_training()
    ari, outcomes = rebuild()
    supported = conclusions(compare(ari), outcomes)
    check_look()
    print("Verified 512 cluster tables, 384 training traces, 896 spatial rows, and 96 summaries.")
    print("B-F direction across both development scopes:", supported)
