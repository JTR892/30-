"""Post-freeze location and query-level ranking measurements for DETAIL and DEPTH."""

import numpy as np

from .detail_probe import fractions
from .seed_statistics import holm, upper_tail


def local_vectors(grids, fields, rectangles, whole, gate=None):
    """Pool at each normalized xyxy box, cropping the nominal grid by the valid field.

    Keep the original canvas padding. A zero local norm falls back to the
    full-field unit vector, with the fallback indicated for that image.
    """
    _, _, rows, cols = grids.shape
    _, _, top, left, height, width = np.asarray(fields, dtype=float).T
    x0, y0, x1, y1 = np.asarray(rectangles, dtype=float).T

    def span(n, pitch, offset, length, low, high):
        edges = np.arange(n+1)*pitch
        begin = (offset+low*length)[:, None]
        end = (offset+high*length)[:, None]
        return np.diff(np.clip(edges, begin, end), axis=1)

    dx = span(cols, 192/cols, left, width, x0, x1)
    dy = span(rows, 128/rows, top, height, y0, y1)
    area = dy[:, :, None]*dx[:, None, :]
    if gate is not None:
        area *= gate
    raw = np.einsum("nchw,nhw->nc", grids, area, dtype=np.float64)
    norm = np.linalg.norm(raw, axis=1)
    ok = norm > 0
    raw[ok] /= norm[ok, None]
    raw[~ok] = whole[~ok]
    return raw, ~ok


def anchor_weights(query_labels, anchor_labels, groups):
    """Balance classes first, then records within class, then images in each record."""
    labels = np.asarray(anchor_labels)
    groups = np.asarray(groups)
    classes = np.unique(labels)
    if len(classes) != 8 or not np.isin(query_labels, classes).all():
        raise ValueError("All eight reference classes are required for seven-way negatives")
    base = np.zeros(len(labels))
    for cls in classes:
        selected = labels == cls
        _, inv, counts = np.unique(groups[selected], return_inverse=True, return_counts=True)
        base[selected] = 1./(len(counts)*counts[inv])
    same = np.asarray(query_labels)[:, None] == labels
    return base*same, base*(~same)/7


def ranking(distance, positive, negative):
    """Return same/different mean distance and the exact half-tie ordering probability.

    A negative anchor contributes its weight times the positive mass at
    strictly shorter distances plus half the positive mass at equal distance.
    """
    order = np.argsort(distance, axis=1, kind='stable')
    d = np.take_along_axis(distance, order, axis=1)
    pos = np.take_along_axis(positive, order, axis=1)
    neg = np.take_along_axis(negative, order, axis=1)
    mass = np.cumsum(pos, axis=1)
    win = ((mass-pos)*neg).sum(axis=1)
    for i in np.flatnonzero((np.diff(d, axis=1) == 0).any(axis=1)):
        prefix = np.r_[0., mass[i]]
        left, right = (np.searchsorted(d[i], d[i], side=side) for side in ('left', 'right'))
        win[i] = .5 * (neg[i] @ (prefix[left]+prefix[right]))
    return np.column_stack(((distance*positive).sum(1), (distance*negative).sum(1), win))


def location_draws(response, boxes, counts, keep):
    """Recompute T in each query-group resample. Exclude all copies of the focal image.

    response is query × 384, averaged across paired seeds. The statistic is
    linear in this array. Rows of counts contain query multiplicities.
    Return NaN when a draw has no selected query or no usable position control.
    """
    delta = fractions(boxes)-fractions(1.-boxes[:, [2, 3, 0, 1]])
    w = np.asarray(counts, dtype=float)
    own = np.einsum("ij,ij->i", delta, response)
    n = w.sum(1, keepdims=True)-w
    totals = w @ (delta @ response.T).T - w*own
    ctrl = np.divide(totals, n, out=np.zeros_like(totals), where=n > 0)
    focus = w * np.asarray(keep)
    denominator = focus.sum(1)
    valid = (denominator > 0) & ~np.any((n == 0) & (focus > 0), axis=1)
    return np.divide((focus*(own-ctrl)).sum(1), denominator,
                     out=np.full(len(w), np.nan), where=valid)


def paired_component(values, seed_draws, groups=None):
    """One direction on equal-fold, matched streams. Missing resamples are flagged."""
    stream = np.asarray(values, dtype=float)
    if stream.shape != (32,) or not np.isfinite(stream).all():
        raise ValueError("Expected 32 finite paired averages across folds")
    boot = stream[seed_draws].mean(1)
    wins = int((stream > 1e-12).sum())
    losses = int((stream < -1e-12).sum())
    lo, hi = np.quantile(boot, [.025, .975])
    g_lo = g_hi = None
    missed = 0
    if groups is not None:
        ok = np.isfinite(groups)
        missed = int((~ok).sum())
        if ok.any():
            g_lo, g_hi = np.quantile(np.asarray(groups)[ok], [.025, .975])
    return dict(mean=float(stream.mean()), wins=wins, losses=losses, ties=32-wins-losses,
                seed_lo=lo, seed_hi=hi, group_lo=g_lo, group_hi=g_hi,
                missing=missed, p_win=upper_tail(wins))


def joint_checks(families):
    """Intersection of required directions within each claim, Holm across three claims.

    Each component row has a scope and a coverage indicator in addition
    to the paired summary. A missing component cannot pass.
    """
    sizes = {'fine': 2, 'B2': 4, 'B3': 4}
    scopes = ('threefold', 'expanded')
    pvalues, outcomes = {}, {}
    for key, n in sizes.items():
        rows = families[key]
        covered = all(sum(r["scope"] == s for r in rows) == n for s in scopes)
        good = covered and all(r["complete"] and r["missing"] == 0 for r in rows)
        pvalues[key] = max(r["p_win"] for r in rows) if covered else 1.
        outcomes[key] = dict(
            complete=good,
            means_positive=covered and all(r["mean"] > 0 for r in rows),
            seeds_positive=covered and all(r["seed_lo"] > 0 for r in rows),
            groups_positive=covered and all(
                r["group_lo"] is not None and r["group_lo"] > 0
                for r in rows if r["scope"] == "threefold"
            ),
        )
    for key, p in holm(pvalues).items():
        tests = outcomes[key]
        tests.update(passed=all(tests.values()) and p <= .05, p_joint=pvalues[key], p_holm=p)
    return outcomes
