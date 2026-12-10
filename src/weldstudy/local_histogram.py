"""Fixed valid-field tiles and local-prototype histograms."""

import numpy as np


def _tile_overlaps(cell_count, offset, length, divisions, stride):
    """Return overlap lengths for every tile interval and feature cell."""
    tile_edges = offset + np.arange(divisions + 1) * (length / divisions)
    cell_edges = np.arange(cell_count + 1) * stride
    starts = np.maximum(tile_edges[:-1, None], cell_edges[None, :-1])
    stops = np.minimum(tile_edges[1:, None], cell_edges[None, 1:])
    return np.maximum(0, stops - starts)


def tiled_descriptors(grid, geometry, *, divisions=4, stride=16):
    """Pool L2-normalized, row-major tiles over the valid resized image.

    Geometry is the native height and width followed by top and left padding
    and the valid resized height and width. Tiles have equal continuous area,
    even when the resized image dimensions are not divisible by their count.
    """
    _, _, top, left, height, width = map(int, geometry)
    rows, columns, channels = grid.shape
    vertical = _tile_overlaps(rows, top, height, divisions, stride)
    horizontal = _tile_overlaps(columns, left, width, divisions, stride)
    # All tiles have positive equal area. Unit normalization cancels the
    # common area divisor, so pooling can use the overlap-weighted sum.
    pooled = np.einsum("ar,bc,rcf->abf", vertical, horizontal, grid, optimize=True)
    pooled = pooled.reshape(divisions * divisions, channels)
    lengths = np.linalg.norm(pooled, axis=1, keepdims=True)
    return pooled / np.where(lengths > 0, lengths, 1)


def prototype_histograms(tile_features, centers):
    """Assign tiles to nearest prototypes and return unit-normalized histograms."""
    n_images, n_tiles, channels = tile_features.shape
    tiles = tile_features.reshape(n_images * n_tiles, channels)
    # The squared norm of a tile is constant across its prototype distances.
    distance_terms = np.square(centers).sum(axis=1) - 2 * (tiles @ centers.T)
    assignments = distance_terms.argmin(axis=1).reshape(n_images, n_tiles)
    counts = np.zeros((n_images, len(centers)), dtype=np.float64)
    np.add.at(counts, (np.arange(n_images)[:, None], assignments), 1)
    return counts / np.linalg.norm(counts, axis=1, keepdims=True)
