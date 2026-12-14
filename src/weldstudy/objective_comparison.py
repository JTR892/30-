"""Registered RC-DEV-GRAY and RC-DEV-LOSS contrasts."""

import numpy as np

from .gray_windows import greater_probability
from .seed_statistics import holm, practical_checks


BRANCHES = dict(reference=("F1", "F2", "F20", "F2s"), window=("G1", "G2"),
                plain=("F3",), spatial=("F4", "F40", "F4s"))
READOUTS = sum(BRANCHES.values(), ())
PRIMARY = ("G1-F1", "G2-F2", "G2-G1", "F3-F1", "F4-F2", "F4-F3", "F4-F1")
FAMILY = PRIMARY + ("J", "I", "F4-F40", "F4-F4s")
PAIRS = PRIMARY + ("F4-F40", "F4-F4s", "F2-F1", "F2-F20", "F2-F2s")
TERMS = {key: tuple(key.split("-")) for key in PAIRS}
TERMS.update(J=("G2", "G1", "F1", "F2"), I=("F4", "F3", "F1", "F2"))


def decisions(small, large, small_pairs, large_pairs):
    """Apply the same family to both stages and retain every failed component."""
    joint = {k: max(small[k]["p_win"], large[k]["p_win"]) for k in FAMILY}
    corrected = holm(joint)
    directions = {}
    for k in FAMILY:
        checks = dict(
            means_positive=min(small[k]["mean"], large[k]["mean"]) > 0,
            seed_bounds_positive=min(small[k]["seed_lo"], large[k]["seed_lo"]) > 0,
            group_bound_positive=small[k]["group_lo"] > 0,
            family_pass=corrected[k] <= .05,
        )
        directions[k] = dict(p_joint=joint[k], p_holm=corrected[k],
                             **checks, replicated=all(checks.values()))
    practical = {k: practical_checks(small[k], large[k], small_pairs[k], large_pairs[k],
                                     directions[k]["replicated"]) for k in PRIMARY}
    improved = all(practical[k]["practical"] for k in ("F4-F1", "F4-F2", "F4-F3"))
    spatial = all(directions[k]["replicated"] for k in ("I", "F4-F40", "F4-F4s"))
    claims = dict(window=practical["G2-F2"]["practical"], combination=improved,
                  spatial_interaction=improved and spatial)
    return directions, practical, claims


def pair_ranking(queries, anchors, query_labels, anchor_labels, left, right):
    """Evaluate two classes after freezing. Distances come from full-field unit rows."""
    distances = 1 - queries @ anchors.T
    result = []
    for same, other in ((left, right), (right, left)):
        rows = distances[query_labels == same]
        a, b = anchor_labels == same, anchor_labels == other
        if not (len(rows) and a.any() and b.any()):
            raise ValueError("Both classes must have queries and anchors")
        result.append(float(np.mean([greater_probability(row[b], row[a]) for row in rows])))
    return tuple(result)
