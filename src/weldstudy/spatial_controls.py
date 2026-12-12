"""Paired spatial readouts for the fixed RC-DEV-AB encoders."""

import numpy as np

from .region_retrieval import region_descriptor


def field_areas(shape, bounds, stride):
    """Pixel counts in each cell for a fitted frame (top, left, height, width)."""
    top, left, height, width = bounds

    def span(size, start, length):
        edges = np.arange(size + 1) * stride
        return np.diff(np.clip(edges - start, 0, length))

    return np.outer(span(shape[0], top, height), span(shape[1], left, width))


def displace(weights, areas):
    """Roll row-major positions by half a turn within each positive area."""
    values = weights.ravel()
    shifted = values.copy()
    moved = 0
    for area in np.unique(areas[areas > 0]):
        indices = np.flatnonzero(areas == area)
        if len(indices) > 1:
            shifted[indices] = np.roll(values[indices], len(indices) // 2)
            moved += len(indices)
    return shifted.reshape(weights.shape), moved


def gate_readouts(grid, weights, geometry, stride=32):
    """Learned, constant and displaced readouts from the same pre-gate grid.

    Return three unit vectors and counts of valid, moved and changed cells.
    A constant is applied in double precision so normalization cancels it.
    """
    h, w, *bounds = geometry
    areas = field_areas(grid.shape[:2], bounds, stride)
    constant = np.average(weights, weights=areas)
    shifted, moved = displace(weights, areas)
    vectors = np.stack([
        region_descriptor(grid * multiplier[..., None], (0, 0, w, h), geometry, stride)
        for multiplier in (weights, constant, shifted)
    ])
    counts = (np.count_nonzero(areas), moved, np.count_nonzero(weights != shifted))
    return vectors, counts


def region_readouts(grids, areas):
    """Read whole, selected and reflected fields on an NHWC batch.

    The first field covers the valid image. Keep the original region rule
    for a zero local vector and return every fallback flag for inspection.
    """
    vectors = np.einsum("nshw,nhwd->nsd", areas, grids, dtype=np.float64)
    lengths = np.linalg.norm(vectors, axis=-1)
    if np.any(lengths[:, 0] == 0):
        raise ValueError("A zero whole-image vector has no cosine direction")
    zero = lengths[:, 1:] == 0
    i, j = np.nonzero(zero)
    vectors[i, j + 1] = vectors[i, 0]
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True), zero
