"""Area-weighted readout of frozen feature maps at source-image rectangles."""

import numpy as np


def region_descriptor(features, rectangle, geometry, stride=16):
    """Read a half-open native xyxy rectangle on a nominal H×W×C feature grid.

    Geometry contains native height and width, top and left padding, then the
    fitted image height and width. A boundary cell contributes only the area
    intersecting the rectangle. The rectangle must have positive area in the image and the pooled
    descriptor must have positive norm.
    """
    height, width, top, left, fit_height, fit_width = map(int, geometry)
    x0, y0, x1, y1 = map(int, rectangle)
    rows, columns, _ = features.shape

    def overlaps(grid_size, native_size, offset, fit_size, start, stop):
        # Work in canvas coordinates multiplied by native_size. This keeps
        # exact integer edges even when resizing maps a boundary between pixels.
        edges = np.arange(grid_size + 1, dtype=np.int64) * stride * native_size
        begin = offset * native_size + start * fit_size
        end = offset * native_size + stop * fit_size
        return np.maximum(0, np.minimum(edges[1:], end) - np.maximum(edges[:-1], begin))

    dx = overlaps(columns, width, left, fit_width, x0, x1)
    dy = overlaps(rows, height, top, fit_height, y0, y1)
    areas = dy[:, None].astype(np.float64) * dx[None, :]
    selected = areas > 0
    mean = np.average(features[selected], axis=0, weights=areas[selected])
    norm = np.linalg.norm(mean)
    if norm == 0:
        raise ValueError("A zero region vector has no cosine direction")
    return mean / norm


def five_neighbors(query_vectors, anchor_vectors, anchor_groups=None):
    """Rank unit vectors by cosine; ties follow the input anchor order."""
    if len(anchor_vectors) < 5:
        raise ValueError("Five neighbors require at least five anchors")
    order = np.argsort(-(query_vectors @ anchor_vectors.T), axis=1, kind="stable")
    if anchor_groups is None:
        return order[:, :5]
    anchor_groups = np.asarray(anchor_groups)
    if len(np.unique(anchor_groups)) < 5:
        raise ValueError("Five distinct-group neighbors require five anchor groups")
    neighbors = []
    for indices in order:
        _, first = np.unique(anchor_groups[indices], return_index=True)
        neighbors.append(indices[np.sort(first)[:5]])
    return np.stack(neighbors)
