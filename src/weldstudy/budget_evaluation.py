"""Predeclared two-by-two comparisons on matched development observations."""

from itertools import product

import numpy as np

from .spatial_evaluation import contrast_name, paired_summary


STOPS = (128, 512)
SEEDS = (17, 42, 101)
MODELS = ("N", "Z")  # baseline and layer4 spatial gate
FIELDS = ("D", "R", "F")  # full field, contrast selection and rotated selection
ARMS = tuple(f"{m}{t}{f}" for m, t, f in product(MODELS, STOPS, FIELDS))


def comparisons():
    """Give equal weight to each fold and paired seed in each contrast."""
    for field in FIELDS:
        n0, n1, z0, z1 = (f"{m}{t}{field}" for m, t in product(MODELS, STOPS))
        # The existing four-term convention subtracts (last - third).
        yield z1, n1, n0, z0
        yield z1, z0
        yield n1, n0
        yield z1, n1
        yield z0, n0
    for model, step in product(MODELS, STOPS):
        prefix = f"{model}{step}"
        for other in ("D", "F"):
            yield prefix + "R", prefix + other


def summarize(series):
    """Arms map to arrays indexed by fold, seed, and observed/resampled draw."""
    for terms in comparisons():
        yield contrast_name(terms), paired_summary(series, terms)


def evaluate_criteria(small, large, small_pairs, large_pairs):
    """Evaluate the budget interaction and the separate 512-step gate claim.

    The rate deltas are Z512R minus N512R, one row per seed. Columns give the
    cross rate, incomplete-penetration and pore retention, and macro cross rate.
    """
    interaction = "(Z512R-N512R)-(Z128R-N128R)"
    gate = "Z512R-N512R"
    change = "Z512R-Z128R"

    def positive(name):
        return (small[name]["lo"] > 0 and small[name]["mean"] > 0 and
                all(large[name][f"seed{seed}"] > 0 for seed in SEEDS))

    a = np.mean(small_pairs, axis=0)
    b = np.mean(large_pairs, axis=0)
    result = {
        "interaction": positive(interaction),
        "gate_model_gained": min(small[change]["mean"], large[change]["mean"]) > 0,
        "long_gate_ari": positive(gate) and min(small[gate]["mean"], large[gate]["mean"]) >= .020,
        "cross": a[0] <= .05 and b[0] <= -.05 and max(large_pairs[:, 0]) < 0,
        "retention": min(*a[1:3], *b[1:3]) >= -.05,
        "macro": max(a[3], b[3]) <= 0,
    }
    result["budget_signal"] = result["interaction"] and result["gate_model_gained"]
    result["joint"] = all(result.values())
    return {name: bool(flag) for name, flag in result.items()}
