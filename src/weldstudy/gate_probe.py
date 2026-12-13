"""RC-DEV-LOOK. Image-only contrasts and post-freeze rectangle geometry."""

import numpy as np


def windows(bounds):
    """All positive-overlap pixels of each of 24 tiles, on the fitted image only."""
    top, left, height, width = map(int, bounds)
    return tuple(
        (slice(top + y*height//4, top + ((y+1)*height+3)//4),
         slice(left + x*width//6, left + ((x+1)*width+5)//6))
        for y in range(4) for x in range(6)
    )


def attenuations(image, bounds):
    """Create all perturbations without consulting a box, label or model.

    Damp the contrast about the median. Pair opposite tiles in the valid image
    and match L1 in the single-channel input space before channel replication.
    """
    areas = windows(bounds)
    result = np.broadcast_to(image, (24, *image.shape)).copy()
    dose = np.zeros(24)
    for i in range(12):
        j = 23-i
        a, b = (image[areas[k]].astype(np.float64) for k in (i, j))
        da, db = np.median(a) - a, np.median(b) - b
        na, nb = np.abs(da).sum(), np.abs(db).sum()
        target = min(na, nb)
        if target > 0:
            for k, x, d, norm in ((i, a, da, na), (j, b, db, nb)):
                result[k][areas[k]] = x + (target/norm)*d
                dose[k] = np.abs(result[k][areas[k]] - x).sum()
    return result, dose


def rotate(boxes):
    """Rotate normalized x0, y0, x1, y1 rectangles by 180 degrees."""
    return 1. - np.asarray(boxes, dtype=np.float64)[..., [2, 3, 0, 1]]


def fractions(boxes, bounds=None):
    """Fraction of each normalized rectangle falling into each reporting cell.

    With bounds, allocate on nominal stride-32 feature cells of the padded frame.
    Otherwise use continuous tiles defined relative to the valid field.
    """
    rect = np.asarray(boxes, dtype=np.float64)
    x0, y0, x1, y1 = np.moveaxis(rect, -1, 0)
    if bounds is None:
        bounds = (0, 0, 128, 192)
    top, left, height, width = np.moveaxis(np.asarray(bounds), -1, 0)

    def axis(lo, hi, start, length, size):
        edges = np.arange(size+1)*32
        u = (start + length*lo)[..., None]
        v = (start + length*hi)[..., None]
        return np.diff(np.clip(edges, u, v), axis=-1) / (v-u)

    rows = axis(y0, y1, top, height, 4)
    cols = axis(x0, x1, left, width, 6)
    return (rows[..., :, None]*cols[..., None, :]).reshape(*rows.shape[:-1], 24)


def own_and_position(maps, boxes, bounds=None):
    """Compute own frame and leave-one-out spatial prior contrasts for each box.

    maps = (queries, seeds or channels, 24). The other queries are evaluated
    at the same normalized position on their own fitted canvases.
    """
    n = len(boxes)
    if n < 2 or maps.shape[0] != n or maps.shape[-1] != 24:
        raise ValueError("The position contrast needs at least two aligned maps")
    back = rotate(boxes)
    diff = fractions(boxes, bounds) - fractions(back, bounds)
    own = np.einsum("isj,ij->is", maps, diff)
    if bounds is None:
        total = diff @ maps.sum(axis=0).T
    else:
        configs, groups = np.unique(bounds, axis=0, return_inverse=True)
        total = np.zeros_like(own, dtype=np.float64)
        for k, config in enumerate(configs):
            d = fractions(boxes, config) - fractions(back, config)
            total += d @ maps[groups == k].sum(axis=0).T
    return own, (total - own)/(n-1)
