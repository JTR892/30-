"""Image-only connected contrast areas for frozen feature-map readout."""

import numpy as np
from scipy.ndimage import label, uniform_filter


def contrast_component(valid):
    """Select one 8-connected high-contrast region inside a gray image."""
    contrast = np.abs(valid - uniform_filter(valid, size=17, mode="reflect"))
    response = uniform_filter(contrast, size=5, mode="reflect")
    height, width = valid.shape
    dy, dx = min(8, height // 4), min(8, width // 4)
    interior = np.s_[dy:height - dy, dx:width - dx]
    inner = response[interior]
    components, count = label(inner > np.percentile(inner, 90), structure=np.ones((3, 3), dtype=bool))
    if count == 0:
        return np.ones_like(valid, dtype=bool), True
    totals = np.bincount(components.ravel(), weights=inner.ravel(), minlength=count + 1)
    selected = np.zeros_like(valid, dtype=bool)
    selected[interior] = components == (1 + totals[1:].argmax())
    return selected, False


def contrast_region_weights(gray, bounds, *, stride=16):
    """Return whole, selected and reflected pixel counts per feature cell.

    Bounds give top, left, height and width in canvas pixels. The companion
    coverage tuple gives selected fraction, pixel overlap, cell overlap and
    whether the selected region falls back to the full valid field.
    """
    top, left, height, width = bounds
    field = np.s_[top:top + height, left:left + width]
    selected, fallback = contrast_component(gray[field])
    reflected = selected[::-1, ::-1]
    masks = np.zeros((3, *gray.shape), dtype=bool)
    masks[0][field] = True
    masks[1][field] = selected
    masks[2][field] = reflected
    rows, columns = (length // stride for length in gray.shape)
    weights = masks.reshape(3, rows, stride, columns, stride).sum(axis=(2, 4))
    area = selected.sum()
    pixel_overlap = (selected & reflected).sum() / area
    cell_overlap = np.minimum(weights[1], weights[2]).sum() / area
    return weights, (area / (height * width), pixel_overlap, cell_overlap, fallback)
