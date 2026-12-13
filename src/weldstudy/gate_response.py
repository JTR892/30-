"""Blind response vectors for RC-DEV-LOOK, independent of the location references."""

import numpy as np
import torch

from .gate_learning import stage_four, spatial_maps
from .spatial_controls import field_areas


@torch.inference_mode()
def probe_batch(model, arm, initial, intact, variants, fields, device):
    """Return (images, intact + 24 interventions, 512) vectors for one backbone.

    Keep the same backend and batch for each image and all its interventions.
    Use double precision after the network, including the spatial reduction.
    """
    n = len(intact)
    views = np.concatenate([intact[:, None], variants], axis=1)
    inputs = torch.from_numpy(views.reshape(n * 25, 1, 128, 192)).to(device)
    features = stage_four(model, inputs)
    maps = spatial_maps(model, features, arm, initial)
    areas = np.stack([field_areas((4, 6), g[2:], 32).ravel() for g in fields]).astype(np.float64)
    areas = np.repeat(areas, 25, axis=0)
    cells = features.cpu().numpy().reshape(n*25, 512, 24)
    result = {}
    for name, weights in maps.items():
        mass = areas if weights is None else areas * weights.cpu().numpy().reshape(n*25, 24)
        pooled = np.einsum("bcj,bj->bc", cells, mass, dtype=np.float64)
        unit = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        result[name] = unit.reshape(n, 25, 512)
    return result


def responses(vectors, centers):
    """Angle from intact, assignments and distance margins at unchanged centers."""
    chord = np.linalg.norm(vectors[:, 1:] - vectors[:, :1], axis=2)
    degrees = np.degrees(2 * np.arcsin(np.minimum(1., chord * .5)))
    # All vectors have unit norm. Centers are the original (non-normalized) means.
    distances = 1. + (centers**2).sum(1) - 2. * (vectors @ centers.T)
    prediction = np.argmin(distances, axis=2)
    first = np.sqrt(np.maximum(0., np.sort(distances, axis=2)[:, :, :2]))
    return degrees, prediction, first[:, :, 1] - first[:, :, 0]
