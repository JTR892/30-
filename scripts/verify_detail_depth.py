"""Verify RC-DEV-DETAIL and RC-DEV-DEPTH from aggregate evidence.

Recompute clustering, paired seed estimates and decisions. Reconstruct
group percentile interpolation, not the private sampling of source records.
Image and model measurements require the separate private archive.
"""
import csv
from itertools import product
from math import comb
from pathlib import Path
from statistics import mean, stdev
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_spatial_ab_counts import LABELS, SUBSETS, SIZES, check
from verify_attention_seeds_counts import individual
from verify_gate_learning import records as previous


DOCS = Path(__file__).resolve().parents[1] / "docs"
REPEATS = range(1, 33)

ARMS = "A2 A3 A4 B2 B3 B4p B4 R4 F2 F3 F4p F4".split()
PRIMARY_PAIRS = ("B2-B4p", "B2-B4", "B3-B4p", "B3-B4")
PAIRS = {pair: pair.split("-") for pair in PRIMARY_PAIRS + (
    "B2-A2", "B3-A3", "B4p-A4", "B4-A4", "B4-B4p", "B4-R4",
    "B2-F2", "B3-F3", "B4p-F4p", "B4-F4", "F4-F4p",
)}
RATES = ("cross", "within_incomplete", "within_pore", "macro")


def records(tag, fields, size=None):
    with (DOCS / f"development_detail_depth_{tag}_20261214.csv").open(
            encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    idx = {tuple(r[k] for k in fields.split()): r for r in rows}
    assert idx and len(idx) == len(rows) and size in (None, len(rows)), tag
    return idx


def rebuild():
    cells = records("cells", "scope fold pair arm", 1536)
    averages = records("averages", "scope arm subset", 48)
    rates = records("rates", "scope arm label", 192)
    history = previous("cells", "scope fold pair arm", 512)
    mapping = {a+"4": a for a in "ABRF"}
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
    rates = records("pair_rates", "scope arm", 24)
    for key, rows in outcomes.items():
        for i, name in enumerate(RATES):
            check(rates[key], name, mean(rows[:, i]))
    return ari, outcomes


def compare(ari):
    rows = records("contrasts", "scope subset contrast", 60)
    order = records("resampling", "subset contrast", 30)
    draws = np.random.Generator(np.random.PCG64(20261213)).integers(0, 32, (20_000, 32))
    weights = np.zeros((20_000, 32), dtype=np.int64)
    np.add.at(weights, (np.arange(20_000)[:, None], draws), 1)
    results = {}
    for scope, subset in product(SIZES, SUBSETS):
        values = {k: ari[scope, subset, k] for k in ARMS}
        for k, (a, b) in PAIRS.items():
            values[k] = values[a] - values[b]
        for first, second, total in [("B2-B4", "B4-B4p", "B2-B4p"), ("B3-B4", "B4-B4p", "B3-B4p")]:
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
            for k, value in valid.items():
                check(r, k, value)
            if subset == "all":
                results[scope, key] = valid
    return results


def practical(stats, outcomes):
    deltas = records("pair_deltas", "scope contrast pair", 990)
    checks = records("practical", "contrast", 4)
    for key, (left, right) in PAIRS.items():
        pair = {}
        for scope in SIZES:
            x = outcomes[scope, left] - outcomes[scope, right]
            for num, row in zip([*REPEATS, "mean"], [*x, x.mean(0)], strict=True):
                for label, v in zip(RATES, row, strict=True):
                    check(deltas[scope, key, str(num)], label, v)
            pair[scope] = x
        if key in PRIMARY_PAIRS:
            a, b = pair["threefold"].mean(0), pair["expanded"].mean(0)
            small, large = stats["threefold", key], stats["expanded", key]
            criteria = dict(
                intervals_positive=min(small["seed_lo"], small["group_lo"], large["seed_lo"]) > 0,
                magnitude=min(small["mean"], large["mean"]) >= .020,
                expanded_always_higher=large["wins"] == 32,
                cross_small=a[0] <= .05,
                cross_large=b[0] <= -.05,
                cross_every_large=(pair["expanded"][:, 0] < 0).all(),
                retention=min(*a[1:3], *b[1:3]) >= -.05,
                macro=max(a[3], b[3]) <= 0,
            )
            criteria["practical"] = all(criteria.values())
            for label, v in criteria.items():
                check(checks[key,], label, int(v))


def support():
    geo = records("geometry", "scope fold role", 8)
    dose = records("dose", "scope fold", 4)
    subsets = records("dose_subsets", "scope fold subset scale")
    coverage = records("coverage", "scope fold subset", 16)
    targets, null, actual, rounded = 0, 0, 0, 0
    anchors = {"threefold": (280, 277, 273), "expanded": (192,)}
    for scope, ns in SIZES.items():
        for i, n in enumerate(ns):
            fold = f"fold{i+1}"
            q, a = (geo[scope, fold, role] for role in ("q", "a"))
            check(q, "n", n)
            check(a, "n", anchors[scope][i])
            for row in (q, a):
                assert 0 <= int(row["small"]) <= int(row["comparable"]) <= int(row["n"])
                assert 0 <= int(row["clear"]) <= int(row["comparable"])-int(row["overlaps_self"])
                assert int(row["raster"]) <= int(row["comparable"])
            for sub, count in (("whole", "n"), ("ok", "comparable"),
                               ("pix", "raster"), ("clear", "clear")):
                row = coverage[scope, fold, sub]
                check(row, "n_query", int(q[count]))
                check(row, "n_anchor", int(a[count]))
                check(row, "available", int(int(q[count]) > 0 and int(row["classes"]) == 8))
            v = dose[scope, fold]
            check(v, "positions", n*384)
            check(v, "no_effect", 2*int(v["zero_targets"]) + int(v["rounded_away"]))
            targets += n*384
            null += int(v["zero_targets"])
            actual += int(v["no_effect"])
            rounded += int(v["rounded_away"])
            assert 0 <= int(v["zero_targets"]) <= n*384
            assert max(float(v[t]) for t in ("mirror_error", "pair_error")) <= 2*float(v["max_error"]) + 1e-12
            for scale in ("fine", "parent"):
                for tag, field in (("all", "comparable"), ("small", "small"),
                                   ("raster", "raster"), ("clear", "clear")):
                    if int(q[field]) > 0:
                        row = subsets[scope, fold, tag, scale]
                        check(row, "n", int(q[field]))
                        assert 0 <= int(row["n_all_zero"]) <= int(row["n"])
                        assert abs(float(row["ref_dose"])-float(row["opp_dose"])) <= float(v["mirror_error"])+1e-10
    assert targets == 1203*384 and 2*null + rounded == actual
    return geo, targets, null, actual, rounded


def verify_rows(rows, geo):
    for item in rows.values():
        sc, tag = item["scope"], item["subset"]
        sizes = list(map(int, item["by_fold"].split()))
        assert len(sizes) == len(SIZES[sc])
        assert all(0 <= n <= m for n, m in zip(sizes, SIZES[sc], strict=True))
        check(item, "n", sum(sizes))
        check(item, "folds", sum(n > 0 for n in sizes))
        if tag in ("all", "small", "clear", "raster"):
            field = "comparable" if tag == "all" else tag
            for i, n in enumerate(sizes, 1):
                check(geo[sc, f"fold{i}", "q"], field, n)


def read_measurements(geo):
    spatial = records("location", "scope subset metric arm scale")
    local = records("ranking", "scope subset arm")
    seeds = records("streams", "scope line subset arm scale pair")
    verify_rows(spatial, geo)
    verify_rows(local, geo)
    for row in spatial.values():
        check(row, "raw", float(row["source"])-float(row["opposite"]))
        check(row, "T", float(row["raw"])-float(row["position"]))
        for field in ("source", "opposite"):
            bound = 180 if row["metric"] == "angle" else 100
            assert 0 <= float(row[field]) <= bound+1e-10
    for row in local.values():
        for pos in ("source", "opposite", "whole"):
            check(row, pos+"_distance_gap", float(row[pos+"_other"])-float(row[pos+"_same"]))
            assert -1e-12 <= float(row[pos+"_q"]) <= 1+1e-12
        check(row, "q_advantage", float(row["source_q"])-float(row["opposite_q"]))

    # Reconstruct the inputs to every direction from its paired endpoints.
    by_scope = {}
    for sc in SIZES:
        estimates = {}

        def stream(line, subset, arm, scale, field):
            return np.array([float(seeds[sc, line, subset, arm, scale, str(i)][field])
                             for i in REPEATS])

        for tag, arm, scale in product(("small", "all"), ("A4", "B4"), ("fine", "parent")):
            if (sc, tag, "angle", arm, scale) not in spatial:
                continue
            row = spatial[sc, tag, "angle", arm, scale]
            src, alt, pos = (stream("P1", tag, arm, scale, x)
                             for x in ("source", "opposite", "position"))
            for k, x in (("source", src), ("opposite", alt), ("position", pos)):
                check(row, k, mean(x))
            estimates[tag, arm, scale] = src-alt-pos
        if ("small", "B4", "fine") in estimates:
            fine = estimates["small", "B4", "fine"]
            estimates["fine", "T_fine"] = fine
            estimates["fine", "T_fine-parent"] = fine-estimates["small", "B4", "parent"]
        for arm in ARMS:
            q = local[sc, "all", arm]
            for key in ("source", "opposite", "whole"):
                values = stream("P2", "all", arm, "Q", key)
                check(q, key+"_q", mean(values))
                estimates[arm, key] = values
        for arm in ("B2", "B3"):
            src = estimates[arm, "source"]
            gap = src-estimates[arm, "opposite"]
            estimates[arm, "source_half"] = src-.5
            estimates[arm, "source_opposite"] = gap
            estimates[arm, "source_B4p"] = src-estimates["B4p", "source"]
            estimates[arm, "advantage_B4p"] = gap-(estimates["B4p", "source"]-estimates["B4p", "opposite"])
        by_scope[sc] = estimates
    return by_scope, local, spatial


def check_directions(inputs, local, spatial):
    rows = records("directions", "scope hypothesis test")
    other = records("between", "scope subset hypothesis test")
    reference = records("decision", "hypothesis", 3)
    rng = np.random.default_rng(20261213)
    draws = rng.integers(32, size=(20000, 32))
    p = {k: [] for k in ("fine", "B2", "B3")}
    marks = {k: [] for k in p}
    for main, source in ((True, rows), (False, other)):
        for r in source.values():
            sc, hyp, label = r["scope"], r["hypothesis"], r["test"]
            x = np.array([float(r["pair"+str(i)]) for i in REPEATS])
            if main:
                np.testing.assert_allclose(x, inputs[sc][hyp, label], atol=1e-12, rtol=0)
            elif hyp == "P2":
                lhs, term = label.split("_")
                a, b = (local[sc, r["subset"], k] for k in lhs.split("-"))
                key = "source_q" if term == "source" else "q_advantage"
                check(r, "mean", float(a[key])-float(b[key]))
            elif hyp == "P1" and label.endswith("_B4-A4"):
                k = label.split("_")[0]
                v = [float(spatial[sc, r["subset"], "angle", a, k]["T"]) for a in ("B4", "A4")]
                check(r, "mean", v[0]-v[1])
            check(r, "mean", mean(x))
            wins = sum(v > 1.e-12 for v in x)
            losses = sum(v < -1.e-12 for v in x)
            check(r, "wins", wins)
            check(r, "losses", losses)
            check(r, "ties", 32-wins-losses)
            low, high = np.percentile(x[draws].mean(1), [2.5, 97.5])
            check(r, "seed_lo", low)
            check(r, "seed_hi", high)
            complete = int(r["folds"]) == len(SIZES[sc])
            check(r, "complete", int(complete))
            group_ok = True
            if sc == "threefold":
                n = 2000-int(r["missing"])
                for side, quantile in (("lo", .025), ("hi", .975)):
                    if n > 0:
                        a, b = (float(r[f"g_{side}_{c}"]) for c in ("a", "b"))
                        weight = (n-1)*quantile % 1
                        check(r, "group_"+side, a*(1-weight)+b*weight)
                    else:
                        assert not r["group_"+side]
                group_ok = n == 2000 and float(r["group_lo"]) > 0
            else:
                assert not r["group_lo"] and not r["group_hi"]
            if main:
                prob = sum(comb(32, j) for j in range(wins, 33))/2**32
                check(r, "p_win", prob)
                p[hyp].append(prob)
                marks[hyp].append(complete and group_ok and low > 0 and mean(x) > 0)

    joint = {k: max(v) if len(v) == (4 if k == "fine" else 8) else 1. for k, v in p.items()}
    adjusted = 0.
    decisions = {}
    for rank, k in enumerate(sorted(joint, key=joint.get)):
        adjusted = min(1., max(adjusted, joint[k]*(3-rank)))
        check(reference[k,], "p_joint", joint[k])
        check(reference[k,], "p_holm", adjusted)
        decisions[k] = adjusted <= .05 and all(marks[k])
        check(reference[k,], "passed", int(decisions[k]))
    return decisions


if __name__ == "__main__":
    scores, endpoints = rebuild()
    practical(compare(scores), endpoints)
    geometry, slots, nulls, zero, rounded = support()
    result = check_directions(*read_measurements(geometry))
    print("Verified 1,536 cluster tables, 512 historical repeats and 4 layer comparisons")
    print(f"Matched positions {slots}, zero targets {nulls}, unchanged inputs {zero}, rounded {rounded}")
    print("Registered decisions", result)
