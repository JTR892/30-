"""Reproduce all public pair tables and check aggregate, privacy-preserving diagnostics."""
import argparse
from itertools import product
from math import comb
from pathlib import Path

from scripts.boundary_analysis import (HOME, check, choose2, describe, external, index, official, read, readout,
                                       tradeoff)


def maximum_overlap(rows):
    """Independent of the private SciPy matching. One column per row."""
    dp = {0: 0}
    for row in rows:
        nxt = {}
        for used, value in dp.items():
            for col, score in enumerate(row):
                bit = 1 << col
                if not used & bit:
                    nxt[used | bit] = max(nxt.get(used | bit, -1), value+score)
        dp = nxt
    return dp[(1 << len(rows))-1]


def same_rows(path, expected):
    actual = read(path)
    if len(actual) != len(expected):
        raise ValueError(f"Wrong length in {path.name}")
    for i, (a, b) in enumerate(zip(actual, expected)):
        if a.keys() != b.keys():
            raise ValueError(f"Wrong columns in {path.name}")
        for field, value in b.items():
            if isinstance(value, float):
                check(value, a[field], (path.name, i, field))
            elif str(value) != a[field]:
                raise ValueError(f"Wrong value in {path.name} row {i} {field}")


def joint_tables(folder, public):
    keys = ("size", "seed", "model", "metric")
    counts = index(public["pairs.csv"], keys+("fit",))
    occ = index(read(folder/"occupancy.csv"), keys+("fit",))
    crosses = index(read(folder/"overlap.csv"), keys)
    changes = index(read(folder/"transitions.csv"), keys)
    if len(occ) != 72 or len(changes) != 36 or set(crosses) != set(changes):
        raise ValueError("Incomplete partitions")
    for k, row in crosses.items():
        size, seed, arm, metric = k
        key = int(size), int(seed), arm, metric
        n = 959 if metric == "defect_ari" else 2209
        t = comb(n, 2)
        a, b = (counts[key+(fit,)] for fit in ("common", "own"))
        grid, h = (list(map(int, row[s].split())) for s in ("counts", "same_pairs"))
        if (len(grid) != 81 or len(h) != 81 or sum(grid) != n or
                any(not 0 <= x <= comb(c, 2) for c, x in zip(grid, h))):
            raise ValueError("Invalid 9 by 9 table")
        mat = [grid[i:i+9] for i in range(0, 81, 9)]
        first, second = [list(map(sum, blocks)) for blocks in (mat, zip(*mat))]
        for fit, sizes, source in [("common", first, a), ("own", second, b)]:
            r = occ[k+(fit,)]
            if sizes != sorted(sizes, reverse=True) or sizes != [int(r[f"n{i}"]) for i in range(1, 10)]:
                raise ValueError("Cluster occupancies differ")
            check(n, r["n"], k)
            check(sum(q > 0 for q in sizes), r["nonempty"], k)
            check(max(sizes), r["largest"], k)
            check(max(sizes)/n, r["largest_share"], k)
            check(choose2(sizes), source["kept"]+source["merged"], k)
            if not 0 <= float(r["gap2_median"]) <= 4.0001:
                raise ValueError("Unexpected normalized-feature gap")
        agreement, same_joint = choose2(grid), sum(h)
        separate, unite = choose2(first)-agreement, choose2(second)-agreement
        ari = describe(t, choose2(first), choose2(second), agreement)["ari"]
        expected = dict(n=n, min_unmatched=n-maximum_overlap(mat), separate=separate, unite=unite,
                        between_fits_ari=ari, same_split=a["kept"]-same_joint, same_rejoined=b["kept"]-same_joint,
                        diff_repaired=a["merged"]-(agreement-same_joint),
                        diff_merged=b["merged"]-(agreement-same_joint),
                        changed_pairs=separate+unite, changed_rate=(separate+unite)/t)
        check(row["n"], n, k)
        for field, v in expected.items():
            check(v, changes[k][field], (k, field))
        if min(expected[f] for f in ("diff_repaired", "diff_merged", "same_split", "same_rejoined")) < 0:
            raise ValueError("Inconsistent class-aware transitions")


def geometry(folder):
    rows = index(read(folder/"geometry.csv"), ("scope", "fold", "pair", "start"))
    if len(rows) != 256:
        raise ValueError("Expected two directions for all 128 development settings")
    for (scope, sizes), pair in product([("threefold", (51, 71, 70)), ("expanded", (1011,))], range(1, 33)):
        for i, n in enumerate(sizes, 1):
            k = scope, f"fold{i}", str(pair)
            a, b = (rows[k+(arm,)] for arm in ("B4p", "B4"))
            for name in ("step_mean", "native_pair_changes", "native_pair_rate"):
                check(a[name], b[name], (k, name))
            for r in (a, b):
                check(r["n"], n, k)
                reach, cross, short, miss = [int(r[v]) for v in ("reach", "crossed", "short", "missed_direction")]
                if reach != miss+cross or n != short+reach or min(cross, miss, short) < 0:
                    raise ValueError("Invalid direction or displacement totals")
                check(reach/n, r["reach_rate"], k)
                check(cross/n, r["cross_rate"], k)
                check(int(r["changed_pairs"])/comb(n, 2), r["pair_rate"], k)
                check(int(r["native_pair_changes"])/comb(n, 2), r["native_pair_rate"], k)
                if not 0 <= int(r["changed_pairs"]) <= comb(n, 2)-comb(n-cross, 2):
                    raise ValueError("More pair changes than possible for the recorded switches")
                if not 0 <= float(r["native_pair_rate"]) <= 1:
                    raise ValueError("Invalid native rate")


def verify(folder):
    public = official()
    for filename, rows in {**public, "readout.csv": readout(), "pore.csv": tradeoff(),
                           "external.csv": external()}.items():
        same_rows(folder/filename, rows)
    joint_tables(folder, public)
    geometry(folder)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tables", type=Path, default=HOME)
    verify(ap.parse_args().tables)
    print("72 ARIs, 36 gate contrasts, 18 fit interactions, 36 overlap tables, 70 readout rows, "
          "48 pore comparisons, 8 external contrasts and 256 direction summaries checked.")
