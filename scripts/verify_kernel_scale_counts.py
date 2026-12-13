"""Reconstruct RC-DEV-KERNEL from anonymous class-by-cluster counts.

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
from verify_spatial_ab_counts import LABELS, SUBSETS, SIZES, check
from verify_attention_seeds_counts import individual, records as previous


DOCS = Path(__file__).resolve().parents[1] / "docs"
REPEATS = range(1, 33)

SCALES = ("128", "256")
ARMS = [arm + size for size in SCALES for arm in "ABCUVXY"]
PAIRS = {a+b+h: (a+h, b+h) for a, b in ("CA", "CB", "BA") for h in SCALES}
DIRECT = {a+b+h: (a+h, b+h) for a, b in ("CX", "CY", "BU", "BV") for h in SCALES}
FAMILY = [*PAIRS, *DIRECT]
EXTRA = [f"{a}128-{a}256" for a in ("A", "B", "C", "U", "V", "X", "Y",
                                     "CA", "CB", "BA", "BU", "BV", "CX", "CY")]


def records(tag, fields, size):
    with (DOCS / f"development_kernel_scale_{tag}_20261213.csv").open(
            encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    idx = {tuple(r[k] for k in fields.split()): r for r in rows}
    assert len(idx) == size == len(rows), tag
    return idx


def rebuild():
    cells = records("cells", "scope fold pair arm", 1792)
    averages = records("averages", "scope arm subset", 56)
    rates = records("rates", "scope arm label", 224)
    history = previous("cells", "scope fold pair arm", 2048)
    mapping = {"A256": "N4", "B256": "Z4", "U256": "C4", "V256": "S4"}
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
    rows = records("contrasts", "scope subset contrast", 112)
    order = records("resampling", "subset contrast", 56)
    draws = np.random.Generator(np.random.PCG64(20261213)).integers(0, 32, (20_000, 32))
    weights = np.zeros((20_000, 32), dtype=np.int64)
    np.add.at(weights, (np.arange(20_000)[:, None], draws), 1)
    results = {}
    for scope, subset in product(SIZES, SUBSETS):
        values = {k: ari[scope, subset, k] for k in ARMS}
        for k, (a, b) in {**PAIRS, **DIRECT}.items():
            values[k] = values[a] - values[b]
        for key in EXTRA:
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
    return passed


def check_questions(passed, accepted):
    questions = records("attribution", "question", 7)
    answers = {}
    for size in SCALES:
        answers["models" + size] = {f"CA{size}", f"CB{size}"} <= passed
        answers["arrangement_C" + size] = {f"CX{size}", f"CY{size}"} <= passed
        answers["arrangement_B" + size] = {f"BU{size}", f"BV{size}"} <= passed
    answers["adopt_C"] = {"CA128", "CB128"} <= set(accepted)
    for name, value in answers.items():
        check(questions[name,], "met", int(value))
    return answers


def check_pairs(stats, outcomes, passed):
    rows = records("pair_deltas", "scope contrast pair", 396)
    checks = records("practical", "contrast", 6)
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
    traces = records("training", "scope fold pair model", 384)
    old = previous("training", "scope fold pair recipe model", 768)
    for scope, sizes in SIZES.items():
        n = 619 if scope == "expanded" else 1024
        for i, r, arm in product(range(1, len(sizes) + 1), REPEATS, "ABC"):
            t = traces[scope, f"fold{i}", str(r), arm]
            assert int(t["n"]) == n and int(t["updates"]) == 128
            assert int(t["new_updates"]) == (128 if arm == "C" else 0)
            for key in ("mean128", "first32", "steps97_128"):
                assert isfinite(float(t[key])) and float(t[key]) >= 0
                if arm in "AB":
                    prior = old[scope, f"fold{i}", str(r), "O", "N" if arm == "A" else "Z"]
                    check(t, key, float(prior[key]))
            if arm == "C":
                change = float(t["kernel_change"])
                assert isfinite(change) and change > 0
            else:
                assert not t["kernel_change"]
    assert sum(int(t["new_updates"]) for t in traces.values()) == 16_384


def main():
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    ari, outcomes = rebuild()
    stats = compare(ari)
    passed = check_family(stats)
    accepted = check_pairs(stats, outcomes, passed)
    answers = check_questions(passed, accepted)
    check_traces()
    print("Verified 3584 ARIs and NMIs, 112 seed intervals, 56 group interpolations, 14 joint directions,")
    print("396 pair-rate rows, 512 previous cells, 256 reused snapshots and 128 new trajectories.")
    print("Reproduced directions", sorted(passed), "attribution", answers, "practical", accepted)


if __name__ == "__main__":
    main()
