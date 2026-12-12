"""Paired ARI contrasts on fixed RC-DEV-AB predictions."""

import numpy as np


# Each tuple contains a positive and a negative term, twice for interactions.
CONTRASTS = (
    ("A1", "A2"), ("A1", "A3"), ("A1", "A4"),
    ("A5", "A6"), ("A5", "A7"), ("A5", "A4"), ("A5", "A1"),
    ("B5", "B4", "B1", "B2"), ("B8", "B7", "B1", "B2"),
    ("B2", "B1"), ("B5", "B4"), ("B8", "B7"),
    ("B2", "B3"), ("B5", "B6"), ("B8", "B9"),
    ("B4", "B1"), ("B5", "B2"), ("B6", "B3"),
    ("B7", "B1"), ("B8", "B2"), ("B9", "B3"), ("B8", "B5"),
)


def contrast_name(terms):
    if len(terms) == 2:
        return "-".join(terms)
    a, b, d, c = terms
    return f"({a}-{b})-({c}-{d})"


def group_draws(groups, rng, repeats=2000):
    """Retain all original query groups for both evaluation subsets."""
    unique, membership = np.unique(groups, return_inverse=True)
    n = len(unique)
    draws = rng.multinomial(n, np.full(n, 1 / n), size=repeats)
    return membership, np.vstack((np.ones(n, dtype=np.int64), draws))


def ari_series(reference, prediction, membership, draws, keep):
    """The first draw is the observed table, followed by matched resamples."""
    counts = np.zeros((draws.shape[1], 8, 8), dtype=np.int64)
    np.add.at(counts, (membership[keep], reference[keep], prediction[keep]), 1)
    tables = (draws @ counts.reshape(-1, 64)).reshape(-1, 8, 8)

    def pairs(x):
        return x * (x - 1) // 2

    total = pairs(tables.sum(axis=(1, 2)))
    same = pairs(tables.sum(axis=2)).sum(axis=1)
    joined = pairs(tables.sum(axis=1)).sum(axis=1)
    overlap = pairs(tables).sum(axis=(1, 2))
    denom = total * (same + joined) - 2 * same * joined
    ari = np.divide(2 * (total * overlap - same * joined), denom,
                    out=np.ones(len(total)), where=denom != 0)
    return ari, tables[0]


def paired_summary(series, terms):
    """Each arm maps to a (fold, seed, draw) array on common group draws."""
    delta = series[terms[0]] - series[terms[1]]
    if len(terms) == 4:
        delta = delta - (series[terms[3]] - series[terms[2]])
    observed = delta[..., 0]
    seeds = observed.mean(axis=0)
    summary = dict(mean=float(observed.mean()), positive=int((observed > 0).sum()),
                   negative=int((observed < 0).sum()), ties=int((observed == 0).sum()),
                   seed17=float(seeds[0]), seed42=float(seeds[1]), seed101=float(seeds[2]))
    if delta.shape[-1] > 1:
        lo, hi = np.quantile(delta[..., 1:].mean(axis=(0, 1)), (0.025, 0.975))
        summary.update(lo=float(lo), hi=float(hi))
    else:
        summary.update(lo=None, hi=None)
    return summary
