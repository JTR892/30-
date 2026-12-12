"""Reconstruct RC-DEV-SEEDS from anonymous class-by-cluster counts.

Only NumPy and the standard library are needed. Regenerates all training-stream
intervals. For query groups it checks interpolation of released order statistics.
Per-image membership, trained states and exposure records remain private.
"""
import csv
from itertools import product
from math import comb, isfinite
from pathlib import Path
from statistics import mean, stdev
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_spatial_ab_counts import LABELS, SUBSETS, SIZES, check, metrics, pairs


DOCS = Path(__file__).resolve().parents[1] / "docs"
REPEATS = range(1, 33)
PAIRS = {
    "G128": ("Z128R", "N128R"), "G512": ("Z512R", "N512R"),
    "GL": ("ZLR", "NLR"), "GT": ("ZTR", "NTR"), "G4": ("Z4", "N4"),
    "GD": ("Z128D", "N128D"), "GF": ("Z128F", "N128F"),
}
DIRECT = {"Z4-C4": ("Z4", "C4"), "Z4-S4": ("Z4", "S4")}
INTERACTIONS = ("G128-G512", "GL-G128", "GT-G128", "G128-GD", "G128-GF")
FAMILY = [*PAIRS, *DIRECT, *INTERACTIONS]
ARMS = sorted({x for p in [*PAIRS.values(), *DIRECT.values()] for x in p})
EXTRA = [f"{m}{a}-{m}{b}" for m in "NZ" for a, b in
         (("512R", "128R"), ("LR", "128R"), ("TR", "128R"), ("128R", "128D"), ("128R", "128F"))]


def records(tag, fields, size):
    with (DOCS / f"development_attention_seeds_{tag}_20261213.csv").open(
            encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    idx = {tuple(r[k] for k in fields.split()): r for r in rows}
    assert len(idx) == size == len(rows), tag
    return idx


def individual(scope, arm, rep, cells, populations):
    class_totals = {name: [0] * 6 for name in LABELS}
    scores = {s: [] for s in SUBSETS}
    for i, n in enumerate(SIZES[scope], 1):
        row = cells[scope, f"fold{i}", str(rep), arm]
        matrix = [list(map(int, row[name].split())) for name in LABELS]
        hits = list(map(int, row["near_hits"].split()))
        margins = tuple(map(sum, matrix))
        assert margins == populations.setdefault((scope, i), margins) and sum(margins) == n
        assert len(hits) == 8
        for j, label in enumerate(LABELS):
            xs = matrix[j]
            assert len(xs) == 8 and min(xs) >= 0 and 0 <= hits[j] <= 5 * margins[j]
            weights = (margins[j], hits[j], pairs(xs), comb(margins[j], 2),
                       sum(x*y for x, y in zip(xs, matrix[5])), margins[j]*margins[5])
            class_totals[label] = [x+y for x, y in zip(class_totals[label], weights)]
        for s, keep in (("all", range(8)), ("nonpore", [0, 1, 2, 3, 4, 6, 7])):
            scores[s].append(metrics([matrix[k] for k in keep], [hits[k] for k in keep]))
    values = {}
    for s, folds in scores.items():
        a, b, c, d = map(sum, zip(*(row[1] for row in folds)))
        avg = {key: mean(q[key] for q, _ in folds) for key in ("ari", "nmi", "near_rate", "occupied")}
        values[s] = dict(avg, same_rate=a/b, different_rate=c/d,
                         largest_share=mean(q["largest"]/q["n"] for q, _ in folds))
    return values, class_totals


def rebuild():
    cells = records("cells", "scope fold pair arm", 2048)
    averages = records("averages", "scope arm subset", 64)
    rates = records("rates", "scope arm label", 256)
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
    rows = records("contrasts", "scope subset contrast", 96)
    order = records("resampling", "subset contrast", 48)
    draws = np.random.Generator(np.random.PCG64(20261213)).integers(0, 32, (20_000, 32))
    weights = np.zeros((20_000, 32), dtype=np.int64)
    np.add.at(weights, (np.arange(20_000)[:, None], draws), 1)
    results = {}
    for scope, subset in product(SIZES, SUBSETS):
        values = {k: ari[scope, subset, k] for k in ARMS}
        for k, (a, b) in {**PAIRS, **DIRECT}.items():
            values[k] = values[a] - values[b]
        for key in [*INTERACTIONS, *EXTRA]:
            a, b = key.split("-")
            values[key] = values[a] - values[b]
        for key in [*FAMILY, *EXTRA]:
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
            if key in FAMILY and subset == "all":
                valid["p_win"] = 1 - sum(comb(32, j) for j in range(wins)) / 2**32
            else:
                assert not r["p_win"]
            for k, value in valid.items():
                check(r, k, value)
            if subset == "all":
                results[scope, key] = valid
    return results


def check_family(stats):
    rows = records("directions", "contrast", 14)
    p = {k: max(stats[s, k]["p_win"] for s in SIZES) for k in FAMILY}
    for k in FAMILY:
        # Equivalent step-down formula based on the distinct observed levels.
        corrected = min(1., max(q*sum(v >= q for v in p.values()) for q in p.values() if q <= p[k]))
        r = rows[k,]
        check(r, "p_joint", p[k])
        check(r, "p_holm", corrected)
        flags = dict(means_positive=all(stats[s, k]["mean"] > 0 for s in SIZES),
                     seed_bounds_positive=all(stats[s, k]["seed_lo"] > 0 for s in SIZES),
                     group_bound_positive=stats["threefold", k]["group_lo"] > 0,
                     family_pass=corrected <= .05)
        flags["replicated"] = all(flags.values())
        for key, passed in flags.items():
            check(r, key, int(passed))
    passed = {k for k in FAMILY if rows[k,]["replicated"] == "1"}
    questions = records("attribution", "question", 5)
    answers = {"P0": "G128" in passed, "P2": {"G4", "Z4-C4", "Z4-S4"} <= passed,
               "P4": {"G128", "G128-GD", "G128-GF"} <= passed}
    for q, letter in (("P1", "L"), ("P3", "T")):
        gain = all(stats[s, f"Z{letter}R-Z128R"]["mean"] > 0 for s in SIZES)
        answers[q] = gain and {"G"+letter, "G"+letter+"-G128"} <= passed
    for q, ok in answers.items():
        check(questions[q,], "met", int(ok))
    return passed, answers


def check_pairs(stats, outcomes, passed):
    rows = records("pair_deltas", "scope contrast pair", 462)
    checks = records("practical", "contrast", 7)
    accepted = []
    for k, (a, b) in PAIRS.items():
        small, large = (outcomes[s, a]-outcomes[s, b] for s in SIZES)
        for scope, x in zip(SIZES, (small, large)):
            for rep, rates in zip([*REPEATS, "mean"], [*x, x.mean(0)]):
                for key, v in zip(("cross", "within_incomplete", "within_pore", "macro"), rates):
                    check(rows[scope, k, str(rep)], key, v)
        u, v = small.mean(0), large.mean(0)
        flags = dict(replicated=k in passed, magnitude=min(stats[s, k]["mean"] for s in SIZES) >= .02,
                     expanded_always_higher=stats["expanded", k]["wins"] == 32,
                     cross_small=u[0] <= .05, cross_large=v[0] <= -.05,
                     cross_every_large=all(large[:, 0] < 0), retention=min(*u[1:3], *v[1:3]) >= -.05,
                     macro=max(u[3], v[3]) <= 0)
        if all(flags.values()):
            accepted.append(k)
        flags["practical"] = k in accepted
        for key, ok in flags.items():
            check(checks[k,], key, int(ok))
    return accepted


def check_traces():
    traces = records("training", "scope fold pair recipe model", 768)
    region = records("regions", "scope fold", 4)
    for scope, sizes in SIZES.items():
        n = 619 if scope == "expanded" else 1024
        for i in range(1, len(sizes)+1):
            fold = f"fold{i}"
            row = region[scope, fold]
            counts = list(map(int, row["cells"].split()))
            assert len(counts) == 24 and min(counts) >= 0 and sum(counts) == int(row["n"]) == n
            assert 0 <= int(row["fallback"]) <= n
            for r, mode, name in product(REPEATS, "OLT", "NZ"):
                t = traces[scope, fold, str(r), mode, name]
                assert int(t["n"]) == n and int(t["updates"]) == (512 if mode == "O" else 128)
                for k in ("mean128", "global128", "first32", "steps97_128", "local128", "steps481_512"):
                    if (k == "local128" and mode != "L") or (k == "steps481_512" and mode != "O"):
                        assert not t[k]
                    else:
                        assert isfinite(float(t[k])) and float(t[k]) >= 0
                expected = float(t["global128"])
                if mode == "L":
                    expected = (expected+float(t["local128"]))/2
                assert abs(expected-float(t["mean128"])) < 1.e-6
    assert sum(int(t["updates"]) for t in traces.values()) == 196608


def main():
    ari, outcomes = rebuild()
    stats = compare(ari)
    passed, answers = check_family(stats)
    accepted = check_pairs(stats, outcomes, passed)
    check_traces()
    print("Verified 4096 ARIs and NMIs, 96 seed intervals, 48 group interpolations, 14 joint directions,")
    print("462 pair-rate rows and 768 trajectory summaries.")
    print("Reproduced directions", sorted(passed), "attribution", answers, "practical", accepted)


if __name__ == "__main__":
    main()
