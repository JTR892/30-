"""RC-DEV-KERNEL contrasts. The training resolution is always primary."""

from .seed_statistics import holm

SCALES = ("128", "256")
PAIRS = ("CA", "CB", "BA")
CONTROLS = ("CX", "CY", "BU", "BV")
DIRECTIONS = {
    pair + size: (pair[0] + size, pair[1] + size)
    for size in SCALES for pair in PAIRS + CONTROLS
}
MODEL_PAIRS = tuple(pair + size for size in SCALES for pair in PAIRS)
EXPLANATORY = {
    **{f"{arm}128-{arm}256": (arm + "128", arm + "256") for arm in "ABCUVXY"},
    **{f"{pair}128-{pair}256": (
        pair[0] + "128", pair[1] + "128", pair[1] + "256", pair[0] + "256"
    ) for pair in PAIRS + CONTROLS},
}


def direction_checks(threefold, expanded):
    """Require a positive direction in both scopes within the 14-test family."""
    joint = {name: max(threefold[name]["p_win"], expanded[name]["p_win"])
             for name in DIRECTIONS}
    corrected = holm(joint)
    result = {}
    for name, p in joint.items():
        a, b = threefold[name], expanded[name]
        checks = dict(
            means_positive=min(a["mean"], b["mean"]) > 0,
            seed_bounds_positive=min(a["seed_lo"], b["seed_lo"]) > 0,
            group_bound_positive=a["group_lo"] > 0,
            family_pass=corrected[name] <= .05,
        )
        result[name] = dict(p_joint=p, p_holm=corrected[name], **checks,
                            replicated=all(checks.values()))
    return result


def attribution(directions, practical):
    """Separate improvement over both models, spatial arrangement, and adoption."""
    outcome = {}
    for size in SCALES:
        for name, pairs in (("models", ("CA", "CB")), ("arrangement_C", ("CX", "CY")),
                            ("arrangement_B", ("BU", "BV"))):
            outcome[name + size] = all(directions[p + size]["replicated"] for p in pairs)
    outcome["adopt_C"] = all(practical[p + "128"]["practical"] for p in ("CA", "CB"))
    return outcome
