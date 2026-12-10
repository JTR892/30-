"""Regularized partial whitening around a training-only feature mean."""

import numpy as np


def fit_covariance_readout(anchors, exponent):
    """Fit the mean and dimension-preserving map from unit training vectors."""
    anchors = np.asarray(anchors, dtype=np.float64)
    mean = anchors.mean(axis=0)
    deviations = anchors - mean
    covariance = (deviations.T @ deviations) / (len(anchors) - 1)
    eigenvalues, directions = np.linalg.eigh(covariance)
    average_variance = eigenvalues.mean()
    if average_variance <= 0:
        raise ValueError("The anchors must have positive total variance")
    gain = ((1 + eigenvalues / average_variance) / 2) ** (-exponent)
    return mean, (directions * gain) @ directions.T


def apply_covariance_readout(vectors, mean, matrix):
    """Apply the frozen map, restore the training mean and unit-normalize."""
    corrected = mean + (vectors - mean) @ matrix
    return corrected / np.linalg.norm(corrected, axis=1, keepdims=True)
