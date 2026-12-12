"""Predeclared RC-DEV-SEEDS contrasts on fixed development data."""

from math import comb

import numpy as np


# Terms have alternating signs. A four-term contrast is (a-b) - (d-c).
DIRECTIONS = {
    "G128": ("Z128R", "N128R"),
    "G512": ("Z512R", "N512R"),
    "G128-G512": ("Z128R", "N128R", "N512R", "Z512R"),
    "GL": ("ZLR", "NLR"),
    "GL-G128": ("ZLR", "NLR", "N128R", "Z128R"),
    "G4": ("Z4", "N4"),
    "Z4-C4": ("Z4", "C4"),
    "Z4-S4": ("Z4", "S4"),
    "GT": ("ZTR", "NTR"),
    "GT-G128": ("ZTR", "NTR", "N128R", "Z128R"),
    "GD": ("Z128D", "N128D"),
    "GF": ("Z128F", "N128F"),
    "G128-GD": ("Z128R", "N128R", "N128D", "Z128D"),
    "G128-GF": ("Z128R", "N128R", "N128F", "Z128F"),
}
MODEL_PAIRS = ("G128", "G512", "GL", "GT", "G4", "GD", "GF")
EXPLANATORY = {
    f"{m}{first}-{m}{second}": (m + first, m + second)
    for first, second in (("512R", "128R"), ("LR", "128R"), ("TR", "128R"),
                          ("128R", "128D"), ("128R", "128F"))
    for m in ("N", "Z")
}


def paired_draws():
    """One common set of bootstrap indices across recipes, folds and scopes."""
    return np.random.default_rng(20261213).integers(32, size=(20_000, 32))


def upper_tail(wins, n=32):
    """One-sided binomial test at probability 1/2. Ties count as non-wins."""
    return sum(comb(n, i) for i in range(wins, n + 1)) / 2**n


def holm(pvalues):
    """Step-down adjustment of one family, retaining ties and original names."""
    result = {}
    running = 0.
    for i, name in enumerate(sorted(pvalues, key=pvalues.get)):
        running = max(running, (len(pvalues) - i) * pvalues[name])
        result[name] = min(1., running)
    return result


def contrast(series, terms, indices):
    """Input arrays are fold × random stream × (observed + query group draws)."""
    delta = sum((-1)**i * series[name] for i, name in enumerate(terms))
    if delta.ndim != 3 or delta.shape[1] != 32:
        raise ValueError("Expected 32 matched streams per fold")
    observed = delta[:, :, 0].mean(axis=0)
    bootstrap = observed[indices].mean(axis=1)
    groups = delta[:, :, 1:].mean(axis=(0, 1))
    lower, upper = np.quantile(bootstrap, [.025, .975])
    g_lo, g_hi = np.quantile(groups, [.025, .975]) if len(groups) else (None, None)
    wins = int((observed > 1e-12).sum())
    losses = int((observed < -1e-12).sum())
    result = dict(mean=observed.mean(), sd=observed.std(ddof=1), wins=wins, losses=losses,
                  ties=len(observed)-wins-losses, seed_lo=lower, seed_hi=upper,
                  group_lo=g_lo, group_hi=g_hi, p_win=upper_tail(wins))
    return result, observed, groups


def direction_checks(small, large):
    """Both scopes must support the same direction. No assumption of independent scopes."""
    combined = {k: max(small[k]["p_win"], large[k]["p_win"]) for k in DIRECTIONS}
    corrected = holm(combined)
    result = {}
    for k in DIRECTIONS:
        checks = dict(
            means_positive=min(small[k]["mean"], large[k]["mean"]) > 0,
            seed_bounds_positive=min(small[k]["seed_lo"], large[k]["seed_lo"]) > 0,
            group_bound_positive=small[k]["group_lo"] > 0,
            family_pass=corrected[k] <= .05,
        )
        result[k] = dict(p_joint=combined[k], p_holm=corrected[k],
                         **checks, replicated=all(checks.values()))
    return result


def practical_checks(small, large, small_pairs, large_pairs, replicated):
    """Rows contain incomplete/pore cross rate, two retentions, and macro cross."""
    a, b = np.mean(small_pairs, axis=0), np.mean(large_pairs, axis=0)
    checks = dict(
        replicated=replicated,
        magnitude=min(small["mean"], large["mean"]) >= .020,
        expanded_always_higher=large["wins"] == 32,
        cross_small=a[0] <= .05,
        cross_large=b[0] <= -.05,
        cross_every_large=np.max(large_pairs[:, 0]) < 0,
        retention=min(*a[1:3], *b[1:3]) >= -.05,
        macro=max(a[3], b[3]) <= 0,
    )
    return dict(**checks, practical=all(checks.values()))


def attribution(directions, small, large):
    """Require an interaction and a gain of the gated network itself for L and T."""
    status = {k: v["replicated"] for k, v in directions.items()}

    def recipe(name):
        delta = f"Z{name}R-Z128R"
        return (status["G" + name] and status[f"G{name}-G128"] and
                min(small[delta]["mean"], large[delta]["mean"]) > 0)

    return {
        "P0": status["G128"],
        "P1": recipe("L"),
        "P2": status["G4"] and status["Z4-C4"] and status["Z4-S4"],
        "P3": recipe("T"),
        "P4": status["G128"] and status["G128-GD"] and status["G128-GF"],
    }
