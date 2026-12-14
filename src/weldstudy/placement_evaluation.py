"""Registered comparisons for moving the gate (C) and fusing existing layers (D/E)."""

from .seed_statistics import holm, practical_checks


BRANCHES = {
    "base": ("A", "B", "D", "E", "B0", "Bs", "D0", "Ds"),
    "early": ("C", "C0", "Cs"),
}
READOUTS = tuple(arm for branch in BRANCHES.values() for arm in branch)
PRIMARY = ("C-A", "C-B", "D-E", "D-B", "D-A")
FAMILY = PRIMARY + ("I", "C-C0", "C-Cs", "D-D0", "D-Ds")
PAIRS = PRIMARY + FAMILY[6:] + ("B-A", "B-B0", "B-Bs", "E-A")
TERMS = {key: tuple(key.split("-")) for key in PAIRS}
# The contrast routine adds terms with alternating signs. I = (D-B) - (E-A).
TERMS["I"] = ("D", "B", "A", "E")


def width(arm):
    return 640 if arm in ("D", "E", "D0", "Ds") else 512


def decisions(small, large, small_pairs, large_pairs):
    """Apply one Holm correction and the prior pair-retention requirements."""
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
    placement = all(practical[k]["practical"] for k in PRIMARY[:2])
    fusion = all(practical[k]["practical"] for k in PRIMARY[2:])
    conclusions = {
        "C": placement,
        "C_spatial": placement and all(directions[k]["replicated"] for k in ("C-C0", "C-Cs")),
        "D": fusion,
        "D_spatial": fusion and all(directions[k]["replicated"] for k in ("I", "D-D0", "D-Ds")),
    }
    return directions, practical, conclusions
