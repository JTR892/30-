"""Post-score diagnostics from aggregate RC-M01 and development records, no fitting."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
import json
from math import comb, isclose
from pathlib import Path
from statistics import mean

from scripts.verify_receipt_main_counts import verify, index

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
HOME = DOCS / "boundary_20261215"
SCOPES = ("threefold", "expanded")
SIZES = (1104, 2208, 4416)
SEEDS = (17, 42, 101)
METRICS = ("defect_ari", "ari")
ARMS = ("baseline", "spatial")
FITS = ("common", "own")
LABELS = ("内凹", "咬边", "成形不良", "未焊透", "未熔合", "气孔", "焊瘤", "裂纹")


def load(path):
    return path.read_text(encoding="utf-8")


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check(a, b, tag):
    if not isclose(float(a), float(b), rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"{tag}: {a} vs {b}")


def choose2(counts):
    return sum(comb(int(v), 2) for v in counts)


def describe(t, r, q, h):
    """t all unordered pairs, r same class, q same cluster, h both."""
    if not (0 < r < t and max(0, r + q - t) <= h <= min(r, q)):
        raise ValueError("Inconsistent pair counts")
    return dict(same=r, different=t-r, kept=h, split=r-h, merged=q-h, apart=t-r-q+h,
                keep_rate=h/r, split_rate=(r-h)/r, merge_rate=(q-h)/(t-r), together_rate=q/t,
                ari=2*(t*h-r*q)/(t*(r+q)-2*r*q))


def official():
    plan, totals, results = [json.loads(load(p)) for p in (
        ROOT / "config/receipt_main.v1.json", DOCS / "receipt_main_pair_totals_20261204.json",
        DOCS / "receipt_main_results_20261204.json")]
    verify(plan, totals, results)
    keys = ("size", "seed", "fit", "metric")
    source = index(totals["rows"], (*keys, "model"))
    scores = index(results["cells"], keys)
    detail, comparisons, sensitivity = [], [], []
    by_key = {}
    for size, seed, metric in product(SIZES, SEEDS, METRICS):
        prefix = dict(size=size, seed=seed, metric=metric)
        for fit in FITS:
            k = size, seed, fit, metric
            for arm in ARMS:
                r = source[k + (arm,)]
                row = describe(*(r[name] for name in ("total_pairs", "reference_pairs", "cluster_pairs", "joint_pairs")))
                check(row["ari"], scores[k][arm], k)
                detail.append(dict(**prefix, fit=fit, model=arm, **row))
                by_key[k + (arm,)] = row
            a, b = (by_key[k + (arm,)] for arm in ARMS)
            delta = {"d_"+col: b[col]-a[col] for col in ("kept", "split", "merged", "keep_rate", "split_rate",
                                                        "merge_rate", "together_rate", "ari")}
            check(delta["d_ari"], scores[k]["delta"], k)
            comparisons.append(dict(**prefix, fit=fit, **delta))
        common, own = (scores[size, seed, fit, metric] for fit in FITS)
        da, db, dd = (own[x]-common[x] for x in (*ARMS, "delta"))
        check(db-da, dd, "paired interaction")
        if size == SIZES[0] and any(by_key[size, seed, "own", metric, a] !=
                                    by_key[size, seed, "common", metric, a] for a in ARMS):
            raise ValueError("The minimum size shares the same fit")
        sensitivity.append(dict(**prefix, a_common=common["baseline"], b_common=common["spatial"],
                                a_own=own["baseline"], b_own=own["spatial"], common_gain=common["delta"],
                                own_gain=own["delta"], a_shift=da, b_shift=db, gain_shift=dd))
    return {"pairs.csv": detail, "paired.csv": comparisons, "fit_shift.csv": sensitivity}


def table_ari(table):
    ref, pred = Counter(), Counter()
    for (i, j), n in table.items():
        ref[i] += n
        pred[j] += n
    return describe(comb(sum(ref.values()), 2), choose2(ref.values()), choose2(pred.values()),
                    choose2(table.values()))["ari"]


def readout():
    """Keep the old three seeds and the later 32 random tuples in separate rows."""
    output = []
    for phase, key, n, methods in [("spatial_ab", "seed", "20261212", ("A1", "A2", "A4", "A3")),
                                    ("detail_depth", "pair", "20261214", ("B4", "B4p", "A4", "R4"))]:
        values = defaultdict(list)
        for r in read(DOCS / f"development_{phase}_cells_{n}.csv"):
            if r["arm"] in methods:
                tab = {(i, j): v for i in LABELS for j, v in enumerate(map(int, r[i].split()))}
                values[r["scope"], int(r[key]), r["arm"]].append(table_ari(tab))
        comparisons = index(read(DOCS / f"development_{phase}_contrasts_{n}.csv"),
                            ("scope", "subset", "contrast"))
        for scope in SCOPES:
            records = []
            for seed in SEEDS if key == "seed" else range(1, 33):
                runs = [values[scope, seed, arm] for arm in methods]
                if any(len(seq) != (3 if scope == "threefold" else 1) for seq in runs):
                    raise ValueError("Missing readout cell")
                b, c, a, alt = map(mean, runs)
                check((b-c)+(c-a), b-a, "decomposition")
                row = dict(study=phase, scope=scope, seed_or_pair=seed, native=b, uniform=c,
                           no_gate=a, alternate=alt, readout=b-c, backbone=c-a,
                           full=b-a, vs_alternate=b-alt)
                output.append(row)
                records.append(row)
            for name, other in zip(("readout", "full", "vs_alternate"), (methods[1], methods[2], methods[3])):
                key2 = (scope, "all", methods[0]+"-"+other)
                row = comparisons[key2]
                check(mean(r[name] for r in records), row["mean"], key2)
                for item in records:
                    check(item[name], row[key+str(item["seed_or_pair"])], key2)
    return output


def tradeoff():
    # The eight rows in the mentor's source table, not an optimization sweep.
    selected = {"oriented_gate": ["N", "Z", "M", "G", "R"], "cross_stage_gate": ["C"],
                "readout_balance": ["L", "R"]}
    out = []
    for source, methods in selected.items():
        path = "development_"+source
        rates = index(read(DOCS / f"{path}_pore_metrics_20261212.csv"), ("scope", "arm", "seed"))
        tabs = defaultdict(dict)
        for r in read(DOCS / f"{path}_contingency_20261212.csv"):
            if r["subset"] == "all":
                cell = tabs[r["scope"], r["arm"], r["seed"], r["fold"]]
                ij = r["reference_cluster"], r["predicted_cluster"]
                if ij in cell:
                    raise ValueError("Repeated contingency cell")
                cell[ij] = int(r["count"])
        for scope, arm, seed in product(SCOPES, methods, map(str, SEEDS)):
            data = rates[scope, arm, seed]
            row = dict(study=source, scope=scope, arm=arm, seed=seed)
            for name, source_col in zip(("cross", "ip", "pore"), ("pore_未焊透", "within_penetration", "within_pore")):
                num, den = (int(data[source_col+s]) for s in ("_num", "_den"))
                row[name+"_hits"], row[name+"_pairs"], row[name] = num, den, num/den
                check(num/den, data[source_col], source_col)
            nf = 3 if scope == "threefold" else 1
            row["ari"] = mean(table_ari(tabs[scope, arm+"U", seed, f"fold{i+1}"]) for i in range(nf))
            out.append(row)
    return out


def external():
    means = index(read(DOCS / "development_frozen_reference_averages_20261212.csv"), ("scope", "subset", "arm"))
    paired = index(read(DOCS / "development_frozen_reference_contrasts_20261212.csv"), ("scope", "subset", "contrast"))
    rows = []
    for scope, contrast in product(SCOPES, ["P1-B1", "P2-B2", "P2-P1", "P2-P3"]):
        a, b = [float(means[scope, "all", arm]["ari"]) for arm in contrast.split("-")]
        check(a-b, paired[scope, "all", contrast]["mean"], contrast)
        rows.append(dict(scope=scope, contrast=contrast, first=a, second=b, difference=a-b))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    tables = dict(official(), **{"readout.csv": readout(), "pore.csv": tradeoff(), "external.csv": external()})
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write(out/name, rows)
        print(name, len(rows))


if __name__ == "__main__":
    main()
