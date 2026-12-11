"""Training-side mutual-neighbor clustering and fixed query assignment."""

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from .features import fit_kmeans


def mutual_neighbor_graph(anchors, *, n_neighbors):
    """Build a binary mutual cosine graph with input-order ties."""
    count = len(anchors)
    if not 1 <= n_neighbors < count:
        raise ValueError("The neighborhood size must be smaller than the anchor count")
    distances = cdist(anchors, anchors, "cosine")
    np.fill_diagonal(distances, np.inf)
    nearest = np.argsort(distances, axis=1, kind="stable")[:, :n_neighbors]
    directed = np.zeros((count, count), dtype=bool)
    directed[np.arange(count)[:, None], nearest] = True
    return directed & directed.T


def fit_mutual_graph(anchors, *, n_neighbors=10, n_clusters=8, seed=0, regularization=0.05):
    """Fit clusters on regularized spectral coordinates of the training anchors."""
    mutual = mutual_neighbor_graph(anchors, n_neighbors=n_neighbors)
    binary_degree = mutual.sum(axis=1)
    n_components, component_labels = connected_components(mutual, directed=False)
    topology = {
        "edges": int(binary_degree.sum() // 2),
        "isolates": int(np.count_nonzero(binary_degree == 0)),
        "components": int(n_components),
        "largest_component": int(np.bincount(component_labels).max()),
    }

    # Every vertex gains the same small additional degree.
    extra_edge_weight = regularization * binary_degree.mean() / (len(anchors) - 1)
    affinity = mutual.astype(np.float64) + extra_edge_weight
    np.fill_diagonal(affinity, 0.0)
    inverse_sqrt_degree = 1 / np.sqrt(affinity.sum(axis=1))
    normalized = affinity * inverse_sqrt_degree[:, None] * inverse_sqrt_degree
    _, eigenvectors = np.linalg.eigh(normalized)
    coordinates = eigenvectors[:, -n_clusters:]
    coordinates = coordinates / np.linalg.norm(coordinates, axis=1, keepdims=True)

    first_fit = fit_kmeans(coordinates.astype(np.float32), k=n_clusters, seed=seed)
    fine_fit = KMeans(
        n_clusters=n_clusters,
        init=first_fit.cluster_centers_.astype(np.float64),
        n_init=1,
        max_iter=300,
        tol=1e-4,
        algorithm="lloyd",
        random_state=seed,
    ).fit(coordinates)
    return fine_fit.labels_, topology


def centroids_for_labels(anchors, labels, *, n_clusters=8):
    """Find one original-space centroid per frozen training cluster."""
    return np.stack([anchors[labels == label].mean(axis=0) for label in range(n_clusters)])


def assign_nearest_centroid(queries, centers):
    """Assign a query independently to a frozen original-space centroid."""
    return cdist(queries, centers, "sqeuclidean").argmin(axis=1)


def assign_neighbor_plurality(neighbors, train_labels, *, n_clusters=8):
    """Choose the largest vote count and resolve ties by the nearest voter."""
    labels = train_labels[neighbors]
    counts = (labels[:, :, None] == np.arange(n_clusters)).sum(axis=1)
    counts_by_neighbor = np.take_along_axis(counts, labels, axis=1)
    closest_winner = counts_by_neighbor.argmax(axis=1)
    return labels[np.arange(len(labels)), closest_winner]
