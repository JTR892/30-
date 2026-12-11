"""Equal-area connected regions from one or two local contrast scales."""

import heapq

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.stats import rankdata

from weldstudy.contrast_region import contrast_component


def grow_connected(score, area):
    """Grow an eight-connected mask from the maximum, breaking ties row-first."""
    height, width = score.shape
    values = score.ravel()
    seen = np.zeros(values.size, dtype=bool)
    selected = np.zeros_like(seen)
    seed = int(values.argmax())
    boundary = [(-float(values[seed]), seed)]
    seen[seed] = True

    for _ in range(area):
        _, current = heapq.heappop(boundary)
        selected[current] = True
        row, col = divmod(current, width)
        for r in range(max(0, row - 1), min(height, row + 2)):
            for c in range(max(0, col - 1), min(width, col + 2)):
                neighbor = r * width + c
                if not seen[neighbor]:
                    seen[neighbor] = True
                    heapq.heappush(boundary, (-float(values[neighbor]), neighbor))
    return selected.reshape(score.shape)


def equal_area_regions(valid):
    """Return single, dual, reflected-dual and original valid-field masks."""
    original, fallback = contrast_component(valid)
    if fallback:
        return original, original, original, original

    area = int(original.sum())
    h, w = valid.shape
    y, x = min(8, h // 4), min(8, w // 4)
    inner = np.s_[y:h - y, x:w - x]

    def response(window):
        background = uniform_filter(valid, window, mode="reflect")
        energy = uniform_filter(np.abs(valid - background), 5, mode="reflect")
        return rankdata(energy[inner], method="average").reshape(energy[inner].shape)

    coarse = response(17)
    single, dual = np.zeros_like(original), np.zeros_like(original)
    single[inner] = grow_connected(coarse, area)
    dual[inner] = grow_connected(np.minimum(response(9), coarse), area)
    return single, dual, dual[::-1, ::-1], original
