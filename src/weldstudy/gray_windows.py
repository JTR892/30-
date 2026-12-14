"""Image-only window selection and post-freeze gray measurements for RC-DEV-GRAY."""

from math import ceil, floor

import numpy as np


def window(image):
    """Nearest ranks on the native uint16 field, before interpolation or padding."""
    if image.ndim != 2 or image.dtype != np.uint16 or not image.size:
        raise ValueError("The window requires a nonempty 16-bit radiograph")
    counts = np.bincount(image.ravel(), minlength=65536).cumsum()
    ranks = [(p * image.size + 99) // 100 for p in (1, 99)]
    return tuple(map(int, np.searchsorted(counts, ranks)))


def stretch(image, limits, dtype=np.float32):
    """Perform clipping in floating point. Keep the original scale for flat windows."""
    lo, hi = limits
    x = image.astype(dtype)
    if hi <= lo:
        return x / 65535
    return np.clip((x - lo) / (hi - lo), 0, 1)


def whole_field(image):
    lo, hi = window(image)
    raw = image.astype(np.float64) / 65535
    view = stretch(image, (lo, hi), np.float64)
    record = dict(height=image.shape[0], width=image.shape[1], low=lo, high=hi,
                  flat=int(hi <= lo), below=int((image < lo).sum()), above=int((image > hi).sum()),
                  changed=int(np.count_nonzero(raw != view)))
    for key, data in (("raw", raw), ("window", view)):
        record.update({key+"_mean": float(data.mean()), key+"_sd": float(data.std()),
                       key+"_zero": int((data == 0).sum()), key+"_saturated": int((data == 1).sum())})
    return record


def regions(shape, boxes):
    """Diagnostic only. Positive-area intersection with pixel cells, no box mutation."""
    height, width = shape
    target = np.zeros(shape, dtype=bool)
    context = np.zeros_like(target)
    for x, y, u, v in boxes:
        if not (0 <= x < u <= width and 0 <= y < v <= height):
            raise ValueError("Expected a previously verified continuous rectangle")
        dx, dy = (u-x)/2, (v-y)/2
        target[floor(y):ceil(v), floor(x):ceil(u)] = True
        context[max(0, floor(y-dy)):min(height, ceil(v+dy)),
                max(0, floor(x-dx)):min(width, ceil(u+dx))] = True
    return target, context & ~target


def local_gray(image, boxes):
    """Union of all same-label rectangles and a disjoint surrounding region."""
    limits = window(image)
    target, ring = regions(image.shape, boxes)
    report = dict(boxes=len(boxes), target_n=int(target.sum()), context_n=int(ring.sum()))
    if not target.any() or not ring.any():
        return report
    x, y = image[target], image[ring]
    lo, hi = limits
    report["clipped"] = int(hi > lo and (min(x.min(), y.min()) < lo or max(x.max(), y.max()) > hi))
    for tag, bounds in (("raw", (0, 65535)), ("window", limits)):
        a, b = (stretch(vals, bounds, np.float64) for vals in (x, y))
        delta = float(a.mean() - b.mean())
        sd = float(b.std()) if b.min() != b.max() else 0.
        report.update({tag+"_mean": float(a.mean()), tag+"_context": float(b.mean()),
                       tag+"_difference": delta, tag+"_absolute": abs(delta),
                       tag+"_sd": sd, tag+"_ratio": abs(delta)/sd if sd else None})
    return report


def greater_probability(one, other):
    """Probability that a uniformly drawn first value exceeds the second, splitting ties."""
    a = np.asarray(one)
    b = np.sort(other)
    left = np.searchsorted(b, a)
    right = np.searchsorted(b, a, side="right")
    return float((left+right).sum() / (2*len(a)*len(b)))
