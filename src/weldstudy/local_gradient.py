"""Fixed local gradient-orientation histograms for gray images."""

import numpy as np
from scipy.ndimage import correlate1d, uniform_filter


_ORIENTATIONS = 9


def local_gradient_maps(valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute unsigned orientation bins and locally normalized magnitudes."""
    valid = np.asarray(valid, dtype=np.float64)
    central_difference = (-0.5, 0.0, 0.5)
    dx = correlate1d(valid, central_difference, axis=1, mode="reflect")
    dy = correlate1d(valid, central_difference, axis=0, mode="reflect")
    magnitude_squared = dx * dx + dy * dy
    local_power = uniform_filter(magnitude_squared, size=9, mode="reflect")
    weight = np.sqrt(magnitude_squared / np.maximum(local_power, 1e-12))
    angle = np.remainder(np.arctan2(dy, dx), np.pi)
    bins = (angle * (_ORIENTATIONS / np.pi)).astype(np.intp) % _ORIENTATIONS
    return bins, weight


def masked_gradient_histogram(
    angle_bins: np.ndarray, weight: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Bin masked pixels within a 2×2 grid of their enclosing rectangle."""
    rows, columns = np.nonzero(mask)
    row_cells = 2 * (rows - rows.min()) // (rows.max() - rows.min() + 1)
    column_cells = 2 * (columns - columns.min()) // (columns.max() - columns.min() + 1)
    cells = 2 * row_cells + column_cells
    indices = _ORIENTATIONS * cells + angle_bins[rows, columns]
    histogram = np.bincount(indices, weights=weight[rows, columns], minlength=4 * _ORIENTATIONS)
    norm = np.linalg.norm(histogram)
    return histogram / norm if norm else histogram
