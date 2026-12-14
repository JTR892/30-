"""Recalculate the RC-DEV-GRAY and RC-DEV-LOSS comparisons from published counts.

Pixels, original XML rectangles and group membership remain private. This
checks published summaries and interpolation, without reconstructing images.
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
from verify_placement import records as previous


DOCS = Path(__file__).resolve().parents[1] / "docs"
REPEATS = range(1, 33)


ARMS = "F1 F2 F20 F2s G1 G2 F3 F4 F40 F4s".split()
PRIMARY_PAIRS = ("G1-F1", "G2-F2", "G2-G1", "F3-F1", "F4-F2", "F4-F3", "F4-F1")
SPATIAL = ("F4-F40", "F4-F4s")
FAMILY = PRIMARY_PAIRS + ("J", "I") + SPATIAL
PAIRS = {k: k.split("-") for k in PRIMARY_PAIRS + SPATIAL + ("F2-F1", "F2-F20", "F2-F2s")}
RATES = ("cross", "within_incomplete", "within_pore", "macro")


def records(tag, fields, size=None):
    with (DOCS / f"development_gray_objective_{tag}_20261214.csv").open(
            encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    idx = {tuple(r[k] for k in fields.split()): r for r in rows}
    assert idx and len(idx) == len(rows) and size in (None, len(rows)), tag
    return idx


def rebuild():
    cells = records("cells", "scope fold pair arm", 1280)
    averages = records("averages", "scope arm subset", 40)
    rates = records("rates", "scope arm label", 160)
    old = previous("cells", "scope fold pair arm", 1408)
    mapping = dict(F1="A", F2="B", F20="B0", F2s="Bs")
    matches = 0
    for (sc, fold, trial, arm), item in cells.items():
        if arm in mapping:
            history = old[sc, fold, trial, mapping[arm]]
            assert all(item[k] == history[k] for k in (*LABELS, "near_hits"))
            matches += 1
    assert matches == 512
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
    rates = records("pair_rates", "scope arm", 20)
    for key, rows in outcomes.items():
        for i, name in enumerate(RATES):
            check(rates[key], name, mean(rows[:, i]))
    return ari, outcomes


def compare(ari):
    rows = records("contrasts", "scope subset contrast", 56)
    order = records("resampling", "subset contrast", 28)
    draws = np.random.Generator(np.random.PCG64(20261213)).integers(0, 32, (20_000, 32))
    weights = np.zeros((20_000, 32), dtype=np.int64)
    np.add.at(weights, (np.arange(20_000)[:, None], draws), 1)
    results = {}
    for scope, subset in product(SIZES, SUBSETS):
        values = {k: ari[scope, subset, k] for k in ARMS}
        for k, (a, b) in PAIRS.items():
            values[k] = values[a] - values[b]
        values["J"] = values["G2-G1"] - values["F2-F1"]
        values["I"] = values["F4-F3"] - values["F2-F1"]
        np.testing.assert_allclose(values["J"], values["G2-F2"] - values["G1-F1"], atol=1e-13, rtol=0)
        np.testing.assert_allclose(values["I"], values["F4-F2"] - values["F3-F1"], atol=1e-13, rtol=0)
        np.testing.assert_allclose(values["F4-F1"], values["F4-F3"] + values["F3-F1"], atol=1e-13, rtol=0)
        for key in (*PAIRS, "J", "I"):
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
            if subset == "all" and key in FAMILY:
                valid["p_win"] = sum(comb(32, j) for j in range(wins, 33))/2**32
            else:
                assert not r["p_win"]
            for k, value in valid.items():
                check(r, k, value)
            if subset == "all":
                results[scope, key] = valid
    return results



def directions(stats):
    tab = records("directions", "contrast", 11)
    p = {name: max(stats[scope, name]["p_win"] for scope in SIZES) for name in FAMILY}
    running, replicated = 0., {}
    for rank, name in enumerate(sorted(p, key=p.get)):
        running = min(1., max(running, p[name]*(len(FAMILY)-rank)))
        row = tab[name,]
        check(row, "p_joint", p[name])
        check(row, "p_holm", running)
        a, b = stats["threefold", name], stats["expanded", name]
        checks = dict(means_positive=min(a["mean"], b["mean"]) > 0,
                      seed_bounds_positive=min(a["seed_lo"], b["seed_lo"]) > 0,
                      group_bound_positive=a["group_lo"] > 0,
                      family_pass=running <= .05)
        replicated[name] = all(checks.values())
        checks["replicated"] = replicated[name]
        for label, value in checks.items():
            check(row, label, int(value))
    return replicated


def practical(stats, outcomes, replicated):
    passed = {}
    deltas = records("pair_deltas", "scope contrast pair", 792)
    checks = records("practical", "contrast", 7)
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
                replicated=replicated[key],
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
            passed[key] = criteria["practical"]
    table = records("decisions", "question", 3)
    combination = all(passed[k] for k in ("F4-F1", "F4-F2", "F4-F3"))
    claims = dict(window=passed["G2-F2"], combination=combination,
                  spatial_interaction=combination and all(replicated[k] for k in ("I", *SPATIAL)))
    for name, value in claims.items():
        check(table[name,], "passed", int(value))
    return claims


def audit():
    key = "scope fold pair model"
    runs = records("training", key, 256)
    replays = records("replay", "scope fold pair arm", 1280)
    motion = records("motion", "scope fold pair role arm", 512)
    counts = dict(threefold=(280, 277, 273), expanded=(192,))
    updates = changed = vectors = queries = 0
    for scope, sizes in SIZES.items():
        for i, n in enumerate(sizes):
            m = counts[scope][i]
            fold = "fold" + str(i+1)
            for pair in map(str, REPEATS):
                for arm in ("F3", "F4"):
                    ix = (scope, fold, pair, arm)
                    training = runs[ix]
                    check(training, "n", 1024 if scope == "threefold" else 619)
                    check(training, "new_updates", 128)
                    updates += int(training["new_updates"])
                    for field in ("matched_initial", "matched_views", "matched_visits"):
                        check(training, field, 1)
                    for field in ("mean128", "first32", "steps97_128"):
                        assert np.isfinite(float(training[field]))
                    if arm == "F4":
                        assert 0 < float(training["kernel_change"]) < float("inf")
                    else:
                        assert not training["kernel_change"]
                for arm in ARMS:
                    row = replays[scope, fold, pair, arm]
                    check(row, "queries", n)
                    assert 0 <= int(row["changes"]) <= n
                    assert all(0 <= float(row[k]) <= 1e-5 for k in ("anchor_max", "query_max"))
                    changed += int(row["changes"])
                    queries += n
                    vectors += n+m
                for role, total in (("query", n), ("train", m)):
                    for arm, limit in (("F2", 24), ("F4", 24)):
                        row = motion[scope, fold, pair, role, arm]
                        check(row, "n", total)
                        assert 0 <= int(row["unchanged_images"]) <= total
                        assert 0 <= int(row["changed"]) <= int(row["moved"]) <= int(row["valid"]) <= limit * total
    assert (updates, queries, vectors) == (32768, 384960, 712000)
    return changed


def gray_audit():
    counts = records("gray_counts", "scope reference", 18)
    support = records("gray_support", "scope reference", 12)
    fields = records("gray_fields", "scope reference region field", 144)
    ranks = records("gray_order", "scope field mode", 24)
    sizes = dict(rc_train=4416, train_union=1548, anchor_union=439,
                 threefold=192, expanded=1011, query_union=1203)
    ip, po = "未焊透", "气孔"
    roles = (ip, po)
    for scope, total in sizes.items():
        check(counts[scope, "all"], "total", total)
        for label in ("all", *roles):
            c = counts[scope, label]
            n = int(c["total"])
            assert 0 < n <= total
            assert 0 <= int(c["flat"]) <= int(c["unchanged"]) <= n
            pixels = int(c["pixels"])
            assert 0 < int(c["changed"]) <= pixels
            for k in ("below", "above"):
                assert 0 <= int(c[k]) <= pixels // 100
            for k in ("zero", "saturated"):
                assert 0 <= int(c["raw_"+k]) <= int(c["window_"+k]) <= pixels
            for k in ("raw", "window"):
                assert int(c[k+"_zero"]) + int(c[k+"_saturated"]) <= pixels
            if label == "all":
                continue
            s = support[scope, label]
            check(s, "total", n)
            check(s, "verified", n)
            check(s, "both", n)
            for k in ("absent", "empty_context", "empty_target", "raw_zero_sd", "window_zero_sd"):
                check(s, k, 0)
            assert not s["reasons"]
            assert 0 <= int(s["multi"]) <= n and int(s["boxes"]) >= n + int(s["multi"])
            assert 0 <= int(s["no_clip"]) == int(s["invariance_n"]) <= n
            assert 0 <= float(s["max_gap"]) < 1.e-9
            for k in ("raw_darker", "window_darker"):
                assert 0 <= int(s[k]) <= n
        for field, mode in product(("mean", "difference"), ("raw", "window")):
            r = ranks[scope, field, mode]
            for label, abbr in zip(roles, ("IP", "PO"), strict=True):
                check(r, abbr, int(support[scope, label]["both"]))
            den = 2 * int(r["IP"]) * int(r["PO"])
            x = float(r["p_ip_gt_po"])
            assert 0 <= x <= 1 and abs(den*x-round(den*x)) < 1e-8
    for (scope, label, region, metric), x in fields.items():
        n = int(counts[scope, label]["total"])
        check(x, "total", n)
        check(x, "available", n)
        assert sum(int(x[k]) for k in ("up", "same", "down")) == n
        assert all(int(x[k]) >= 0 for k in ("up", "same", "down"))
        if region == "boxes" and metric == "ratio":
            assert int(x["same"]) >= int(support[scope, label]["invariance_n"])
        for group in ("raw", "window", "change"):
            v = [float(x[group+"_"+k]) for k in ("q1", "median", "q3")]
            assert np.isfinite(v).all() and v[0] <= v[1] <= v[2]
            if group != "change" and metric != "ratio":
                assert (-1 if metric == "difference" else 0) <= v[0] <= v[-1] <= 1
    for label in roles:
        for sources in (counts, support):
            all_focus = sources["rc_train", label]
            assert all(v == sources["query_union", label][k] for k, v in all_focus.items() if k != "scope")
            for k, val in all_focus.items():
                if k not in ("scope", "reference", "max_gap", "reasons"):
                    assert int(val) == sum(int(sources[sc, label][k]) for sc in SIZES)
        for field, mode in product(("mean", "difference"), ("raw", "window")):
            assert ranks["rc_train", field, mode]["p_ip_gt_po"] == ranks["query_union", field, mode]["p_ip_gt_po"]
    return tuple(int(counts["rc_train", k]["total"]) for k in roles)


def mixed_pairs():
    cells = records("cells", "scope fold pair arm", 1280)
    parts = records("gray_pairs", "scope fold band", 18)
    rates = records("pair_rates", "scope arm", 20)
    totals = {}
    for sc, sizes in SIZES.items():
        folds = [f"fold{i+1}" for i in range(len(sizes))]
        for fold in folds:
            for arm in ("F2", "G2"):
                same, denom = 0, 0
                for i in REPEATS:
                    r = cells[sc, fold, str(i), arm]
                    a, b = (list(map(int, r[k].split())) for k in ("未焊透", "气孔"))
                    same += sum(x*y for x, y in zip(a, b, strict=True))
                    denom += sum(a)*sum(b)
                check(parts[sc, fold, "all"], arm, same)
                check(parts[sc, fold, "all"], "samples", denom)
            a = parts[sc, fold, "all"]
            for band in ("low", "high"):
                q = parts[sc, fold, band]
                assert 0 <= float(q["q1"]) < float(q["q3"]) <= 1
                for key in ("q1", "q3"):
                    check(q, key, float(a[key]))
                assert int(q["pairs"]) >= (int(a["pairs"])+3)//4
            for key in ("pairs", "F2", "G2"):
                assert sum(int(parts[sc, fold, band][key]) for band in ("low", "high")) <= int(a[key])
        for band in ("all", "low", "high"):
            pool = parts[sc, "pooled", band]
            assert not pool["q1"] and not pool["q3"]
            for key in ("pairs", "F2", "G2", "samples", "unavailable"):
                check(pool, key, sum(int(parts[sc, f, band][key]) for f in folds))
            if band == "all":
                totals[sc] = int(pool["pairs"])
                for arm in ("F2", "G2"):
                    check(pool, arm+"_rate", float(rates[sc, arm]["cross"]))
    for row in parts.values():
        check(row, "unavailable", 0)
        n = int(row["pairs"])*32
        check(row, "samples", n)
        for k in ("F2", "G2"):
            assert 0 <= int(row[k]) <= n
            check(row, k+"_rate", int(row[k])/n)
        check(row, "change", (int(row["G2"])-int(row["F2"]))/n)
    return totals


def ranks():
    values = records("ranking", "scope fold pair arm", 1280)
    overview = records("ranking_means", "scope arm", 20)
    for sc, arm in product(SIZES, ARMS):
        rows = [values[sc, f"fold{i+1}", str(j), arm]
                for i in range(len(SIZES[sc])) for j in REPEATS]
        for row in rows:
            ip, po = float(row["IP"]), float(row["PO"])
            assert 0 <= min(ip, po) <= max(ip, po) <= 1
            check(row, "balanced", (ip + po) / 2)
        for k in ("IP", "PO", "balanced"):
            check(overview[sc, arm], k, mean(float(row[k]) for row in rows))


def verify():
    scores, rates = rebuild()
    estimates = compare(scores)
    confirmed = directions(estimates)
    claims = practical(estimates, rates, confirmed)
    subjects = gray_audit()
    cross = mixed_pairs()
    ranks()
    shifts = audit()
    print("Rebuilt 1,280 cluster tables, including 512 earlier readouts")
    print("Training-scope IP and PO counts", subjects, "cross-pairs", cross)
    print("Eleven directions", sum(confirmed.values()), "supported")
    print("Seven practical tests, three joint decisions", claims)
    print("32,768 new updates, 712,000 vectors, cross-device assignment differences", shifts)


if __name__ == "__main__":
    verify()
