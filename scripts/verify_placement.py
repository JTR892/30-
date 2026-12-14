"""Reconstruct RC-DEV-PLACE from released aggregate counts.

Recompute the eleven readouts, ten directions, five practical comparisons and
four claims. Quantile interpolation can be verified here. Drawing the original
record groups and reproducing raw feature values require the private archive.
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
from verify_detail_depth import records as depth
from verify_gate_learning import records as earlier_training
from verify_kernel_scale_counts import records as kernel


DOCS = Path(__file__).resolve().parents[1] / "docs"
REPEATS = range(1, 33)


ARMS = "A B C D E B0 Bs C0 Cs D0 Ds".split()
PRIMARY_PAIRS = ("C-A", "C-B", "D-E", "D-B", "D-A")
SPATIAL = ("C-C0", "C-Cs", "D-D0", "D-Ds")
FAMILY = PRIMARY_PAIRS + ("I",) + SPATIAL
PAIRS = {k: k.split("-") for k in PRIMARY_PAIRS + SPATIAL + ("E-A", "B-A", "B-B0", "B-Bs")}
RATES = ("cross", "within_incomplete", "within_pore", "macro")


def records(tag, fields, size=None):
    with (DOCS / f"development_placement_{tag}_20261214.csv").open(
            encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    idx = {tuple(r[k] for k in fields.split()): r for r in rows}
    assert idx and len(idx) == len(rows) and size in (None, len(rows)), tag
    return idx


def rebuild():
    cells = records("cells", "scope fold pair arm", 1408)
    averages = records("averages", "scope arm subset", 44)
    rates = records("rates", "scope arm label", 176)
    old = kernel("cells", "scope fold pair arm", 1792)
    prior = depth("cells", "scope fold pair arm", 1536)
    mapping = dict(A="A128", B="B128", B0="U128", Bs="V128")
    matches = 0
    for (sc, fold, trial, arm), item in cells.items():
        if arm in mapping:
            history = old[sc, fold, trial, mapping[arm]]
            assert all(item[k] == history[k] for k in (*LABELS, "near_hits"))
            matches += 1
        if arm in ("A", "B"):
            history = prior[sc, fold, trial, arm+"4"]
            assert all(item[k] == history[k] for k in (*LABELS, "near_hits"))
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
    rates = records("pair_rates", "scope arm", 22)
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
        values["I"] = values["D-E"] - values["B-A"]
        np.testing.assert_allclose(values["I"], values["D-B"] - values["E-A"], atol=1.e-13, rtol=0)
        np.testing.assert_allclose(values["C-A"], values["C-B"] + values["B-A"], atol=1.e-13, rtol=0)
        np.testing.assert_allclose(values["D-A"], values["D-E"] + values["E-A"], atol=1.e-13, rtol=0)
        for key in (*PAIRS, "I"):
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
    tab = records("directions", "contrast", 10)
    p = {name: max(stats[scope, name]["p_win"] for scope in SIZES) for name in FAMILY}
    running, replicated = 0., {}
    for rank, name in enumerate(sorted(p, key=p.get)):
        running = min(1., max(running, p[name]*(10-rank)))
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
    deltas = records("pair_deltas", "scope contrast pair", 858)
    checks = records("practical", "contrast", 5)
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
    table = records("decisions", "question", 4)
    early = passed["C-A"] and passed["C-B"]
    joint = passed["D-E"] and passed["D-A"] and passed["D-B"]
    claims = dict(C=early, D=joint,
                  C_spatial=early and replicated["C-C0"] and replicated["C-Cs"],
                  D_spatial=joint and replicated["I"] and replicated["D-D0"] and replicated["D-Ds"])
    for name, value in claims.items():
        check(table[name,], "passed", int(value))
    return claims


def audit():
    key = "scope fold pair model"
    runs = records("training", key, 384)
    old = earlier_training("training", key, 384)
    replays = records("replay", "scope fold pair arm", 1408)
    motion = records("motion", "scope fold pair role arm", 512)
    counts = dict(threefold=(280, 277, 273), expanded=(192,))
    updates = changed = vectors = queries = 0
    for scope, sizes in SIZES.items():
        for i, n in enumerate(sizes):
            m = counts[scope][i]
            fold = "fold" + str(i+1)
            for pair in map(str, REPEATS):
                for arm in "ABC":
                    ix = (scope, fold, pair, arm)
                    training = runs[ix]
                    check(training, "n", 1024 if scope == "threefold" else 619)
                    check(training, "updates", 128)
                    check(training, "new_updates", 128 if arm == "C" else 0)
                    updates += int(training["new_updates"])
                    for field in ("mean128", "first32", "steps97_128"):
                        val = float(training[field])
                        assert 0 <= val < float("inf")
                        if arm in "AB":
                            check(old[ix], field, val)
                    if arm == "C":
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
                    for arm, limit in (("B", 24), ("C", 384)):
                        row = motion[scope, fold, pair, role, arm]
                        check(row, "n", total)
                        assert 0 <= int(row["unchanged_images"]) <= total
                        assert 0 <= int(row["changed"]) <= int(row["moved"]) <= int(row["valid"]) <= limit * total
    assert (updates, queries, vectors) == (16384, 423456, 783200)
    return changed


if __name__ == "__main__":
    scores, rates = rebuild()
    estimates = compare(scores)
    confirmed = directions(estimates)
    print("Rebuilt 1,408 cluster tables with 512 historical controls")
    print("Ten registered directions", sum(confirmed.values()), "supported")
    print("Five practical comparisons and claims", practical(estimates, rates, confirmed))
    print("16,384 updates, 783,200 vectors, cross-device assignment differences", audit())
