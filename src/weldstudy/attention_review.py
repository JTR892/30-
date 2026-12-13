"""Descriptive checks on two frozen readouts of the same encoder and queries."""

from math import comb

import numpy as np


def angular_sum(left, right):
    """Sum paired angles in degrees for unit vectors in the same coordinate system."""
    chord = np.linalg.norm(left - right, axis=1)
    return float(np.degrees(2 * np.arcsin(np.minimum(chord / 2, 1))).sum())


def replaced_neighbors(left, right):
    """Number of slots replaced, ignoring reordering in a row of unique neighbors."""
    retained = (left[:, :, None] == right[:, None, :]).any(axis=2)
    return int(left.size - retained.sum())


def changed_pairs(left, right):
    """Unordered pairs that were together in exactly one of two partitions."""
    def pairs(labels):
        _, n = np.unique(labels, axis=0, return_counts=True)
        return sum(comb(int(x), 2) for x in n)

    joined = np.column_stack((left, right))
    return pairs(left) + pairs(right) - 2 * pairs(joined)


def batch_companions(size, steps, batch):
    """Distinct other images compared per item when cycling a single permutation.

    Permutation changes which images fill the positions, not the count distribution.
    This is a description of the schedule, independent of image classes.
    """
    met = [set() for _ in range(size)]
    for start in range(0, steps * batch, batch):
        block = [(start + j) % size for j in range(batch)]
        for i in block:
            met[i].update(block)
    return [len(others - {i}) for i, others in enumerate(met)]
