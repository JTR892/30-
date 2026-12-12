"""Two-stage anchor fit and prediction replay for RC-DEV-AB."""

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from .features import fit_kmeans
from .region_retrieval import five_neighbors


def fit_anchors(anchors):
    """Use the same eight-center fit on the training anchors for either line."""
    initial = fit_kmeans(anchors.astype(np.float32), k=8, seed=0)
    refined = KMeans(n_clusters=8, init=initial.cluster_centers_.astype(np.float64),
                     n_init=1, max_iter=300, tol=0.0001, algorithm="lloyd", random_state=0)
    refined.fit(anchors.astype(np.float64))
    return refined.cluster_centers_, refined.labels_


def assign_queries(queries, centers, anchors, anchor_groups, *, line):
    """A uses cosine, B uses Euclidean. The five neighbors have distinct groups."""
    metric = {"A": "cosine", "B": "sqeuclidean"}[line]
    return (cdist(queries, centers, metric).argmin(axis=1),
            five_neighbors(queries, anchors, anchor_groups))
