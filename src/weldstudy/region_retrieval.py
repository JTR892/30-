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


def paired_context_windows(roi, neighbor, image_shape):
    """Return disjoint native crop rectangles with equal context parallel to their shared edge.

    Input rectangles are adjacent, equal-size, half-open xyxy; image_shape is
    (height, width). Each output is ready to slice before resizing.
    """
    height, width = image_shape
    x0, y0, x1, y1 = roi
    nx0, ny0, nx1, ny1 = neighbor
    if x1 - x0 != nx1 - nx0 or y1 - y0 != ny1 - ny0:
        raise ValueError("Paired cores must have the same dimensions")
    if y0 == ny0 and (x1 == nx0 or nx1 == x0):
        margin = (y1 - y0) // 4
        top, bottom = max(0, y0 - margin), min(height, y1 + margin)
        return (x0, top, x1, bottom), (nx0, top, nx1, bottom)
    if x0 == nx0 and (y1 == ny0 or ny1 == y0):
        margin = (x1 - x0) // 4
        left, right = max(0, x0 - margin), min(width, x1 + margin)
        return (left, y0, right, y1), (left, ny0, right, ny1)
    raise ValueError("Paired cores must share a complete horizontal or vertical edge")


def box_geometry(rectangles, image_shapes):
    """Describe native xyxy boxes by relative center and log width/height."""
    x0, y0, x1, y1 = np.asarray(rectangles, dtype=np.float64).T
    height, width = np.asarray(image_shapes, dtype=np.float64).T
    return np.column_stack(((x0 + x1) / (2 * width), (y0 + y1) / (2 * height),
                            np.log((x1 - x0) / width), np.log((y1 - y0) / height)))


def geometry_matched_anchors(query_geometry, anchor_geometry, count=50):
    """Choose each query's closest training boxes; equal distances follow anchor order."""
    if not 1 <= count <= len(anchor_geometry):
        raise ValueError("Candidate count must be between one and the number of anchors")
    center = anchor_geometry.mean(axis=0)
    spread = anchor_geometry.std(axis=0)
    # Constant training coordinates carry no information about anchor ordering.
    spread = np.where(spread > 0, spread, 1)
    queries = (query_geometry - center) / spread
    anchors = (anchor_geometry - center) / spread
    squared_distance = np.square(queries[:, None, :] - anchors).sum(axis=2)
    return np.argsort(squared_distance, axis=1, kind="stable")[:, :count]
