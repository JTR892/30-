"""RC-DEV-PRE contrasts for one external checkpoint and three historical seeds."""

import numpy as np


CONTROL_SEEDS = (17, 42, 101)
COMPARISONS = (
    ("P1", "B1"), ("P2", "B2"), ("P3", "B3"),
    ("P1", "B4"), ("P2", "B5"), ("P3", "B6"),
    ("P1", "B7"), ("P2", "B8"), ("P3", "B9"),
    ("U1", "B1"), ("U2", "B2"), ("U3", "B3"),
    ("P1", "U1"), ("P2", "U2"), ("P3", "U3"),
    ("P2", "P1"), ("P2", "P3"), ("U2", "U1"), ("U2", "U3"),
)


def reference_difference(reference, control):
    """Reference is fold × 1 × draw. Only a B control has three seeds.

    For each common resample, average over folds and available control seeds
    before computing quantiles. Index zero holds the observed sample.
    """
    folds, replicas, draws = reference.shape
    if replicas != 1 or control.shape not in ((folds, 1, draws), (folds, 3, draws)):
        raise ValueError("Expected one reference and either one or three controls per fold")
    delta = reference - control
    point = delta[:, :, 0]
    by_seed = point.mean(axis=0) if control.shape[1] == 3 else (None,) * 3
    values = delta[:, :, 1:].mean(axis=(0, 1))
    lo, hi = np.quantile(values, [.025, .975]) if len(values) else (None, None)
    return dict(mean=point.mean(), positive=(point > 0).sum(), negative=(point < 0).sum(),
                ties=(point == 0).sum(), seed17=by_seed[0], seed42=by_seed[1],
                seed101=by_seed[2], lo=lo, hi=hi), values


def pair_rates(matrices, *, pore, incomplete):
    """One condition and seed. Sum integer pairs within each fold only."""
    counts = np.asarray(matrices, dtype=np.int64)
    sizes = counts.sum(axis=2)

    def pairs(n):
        return n * (n - 1) // 2

    within = pairs(counts).sum(axis=(0, 2)) / pairs(sizes).sum(axis=0)
    rest = np.arange(counts.shape[1]) != pore
    mixed = (counts * counts[:, pore:pore+1]).sum(axis=(0, 2))
    totals = (sizes * sizes[:, pore:pore+1]).sum(axis=0)
    return np.array([mixed[incomplete] / totals[incomplete], within[incomplete],
                     within[pore], np.mean(mixed[rest] / totals[rest])])


def registered_checks(small, large, small_deltas, large_deltas):
    """Return individual checks on full eight-class ARI and paired rates.

    Rate deltas have one row per control seed. Columns are the two-class
    cross rate, the two retention rates and the macro cross rate, in [−1, 1].
    """
    a, b = small_deltas.mean(axis=0), large_deltas.mean(axis=0)
    score = (small["mean"] >= .020 and large["mean"] >= .020 and small["lo"] > 0
             and all(large[f"seed{s}"] > 0 for s in CONTROL_SEEDS))
    cross = a[0] <= .05 and b[0] <= -.05 and np.all(large_deltas[:, 0] < 0)
    retention = np.all(a[1:3] >= -.05) and np.all(b[1:3] >= -.05)
    macro = a[3] <= 0 and b[3] <= 0
    return dict(ari=bool(score), cross=bool(cross), retention=bool(retention),
                macro=bool(macro), joint=bool(score and cross and retention and macro))
