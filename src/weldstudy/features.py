"""Pre-projection feature extraction and train-side K-means."""

from collections.abc import Sequence

import numpy as np
import torch
from sklearn.cluster import AgglomerativeClustering, KMeans

from .augment import RadiographViews
from .masked_data import MaskedArrayDataset
from .models import SimCLRModel


@torch.inference_mode()
def extract_features(
    model: SimCLRModel,
    dataset: MaskedArrayDataset,
    transform: RadiographViews,
    indices: Sequence[int],
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Return normalized GAP vectors in the requested order, with frozen BN."""
    model.eval()
    batches = []
    for start in range(0, len(indices), batch_size):
        images = torch.stack([transform.evaluation(dataset[i]) for i in indices[start:start + batch_size]])
        features = model.encode(images.to(device))
        norms = torch.linalg.vector_norm(features, dim=1, keepdim=True)
        if not torch.isfinite(norms).all() or (norms == 0).any():
            raise FloatingPointError("GAP features must have finite positive norms")
        batches.append((features / norms).cpu().numpy())
    return np.concatenate(batches)


def fit_kmeans(training_features: np.ndarray, *, k: int = 9, seed: int = 0) -> KMeans:
    """Fit centers using the supplied training vectors."""
    return KMeans(n_clusters=k, n_init=20, max_iter=300, random_state=seed).fit(training_features)


def fit_ward_centers(training_features: np.ndarray, *, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return Ward memberships and their centroids in first-anchor order."""
    memberships = AgglomerativeClustering(n_clusters=k, metric="euclidean", linkage="ward").fit_predict(
        training_features
    )
    labels, first = np.unique(memberships, return_index=True)
    order = labels[np.argsort(first)]
    numbering = np.empty(k, dtype=np.intp)
    numbering[order] = np.arange(k)
    canonical = numbering[memberships]
    centers = np.stack([training_features[canonical == i].mean(axis=0) for i in range(k)])
    return canonical, centers


def cluster_representative_indices(
    training_features: np.ndarray, memberships: np.ndarray, *, per_cluster: int
) -> np.ndarray:
    """Select one or two observed training representatives per existing cluster."""
    if per_cluster not in (1, 2):
        raise ValueError("Expected one or two representatives per cluster")

    def closest_to_mean(indices):
        # Two points have equal distance to their shared midpoint.
        if len(indices) <= 2:
            return indices[0]
        vectors = training_features[indices].astype(np.float64)
        return indices[np.square(vectors - vectors.mean(axis=0)).sum(axis=1).argmin()]

    representatives = []
    for cluster in np.unique(memberships):
        indices = np.flatnonzero(memberships == cluster)
        vectors = training_features[indices].astype(np.float32)
        if per_cluster == 2 and np.any(vectors != vectors[0]):
            labels = fit_kmeans(vectors, k=2, seed=0).labels_
            representatives.extend(closest_to_mean(indices[labels == i]) for i in np.unique(labels))
        else:
            representatives.append(closest_to_mean(indices))
    return np.sort(representatives)


def fit_scoped_centers(training_features: np.ndarray, common_count: int, *, seed: int = 0) -> dict[str, KMeans]:
    """Fit Sr and its common S25 prefix once each, reusing the fit if they coincide."""
    if not 1 <= common_count <= len(training_features):
        raise ValueError("The common fit must be a nonempty prefix of the training scope")
    main = fit_kmeans(training_features, seed=seed)
    common = main if common_count == len(training_features) else fit_kmeans(training_features[:common_count], seed=seed)
    return {"Sr": main, "S25": common}
