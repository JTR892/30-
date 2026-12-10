"""Train-side linear removal of whole-image mean gray from embeddings."""

import numpy as np


def fit_gray_direction(embeddings, means):
    """Fit the slope of each embedding coordinate on one gray statistic."""
    center = float(np.mean(means))
    gray = means - center
    variation = np.dot(gray, gray)
    if variation == 0:
        return center, np.zeros(embeddings.shape[1], dtype=np.float64)
    centered_embeddings = embeddings - embeddings.mean(axis=0)
    return center, (gray @ centered_embeddings) / variation


def remove_gray_association(embeddings, means, center, slope):
    """Remove the fitted mean-gray component and unit-normalize each row."""
    residual = embeddings - (means - center)[:, None] * slope
    lengths = np.linalg.norm(residual, axis=1, keepdims=True)
    return residual / np.where(lengths > 0, lengths, 1)
