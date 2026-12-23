"""Held-out cell-type clustering utility for GEFMs."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score


def cell_type_clustering_ari(
    embeddings: np.ndarray,
    cell_types: np.ndarray,
    *,
    seed: int = 42,
    n_init: int = 20,
) -> float:
    """Cluster held-out cell embeddings and return adjusted Rand index."""
    x = np.asarray(embeddings)
    labels = np.asarray(cell_types)
    if x.ndim != 2 or len(x) != len(labels):
        raise ValueError("embeddings must be (cells, features) and match cell_types.")
    n_clusters = int(np.unique(labels).size)
    if n_clusters < 2:
        raise ValueError("At least two held-out cell types are required.")
    predicted = KMeans(n_clusters=n_clusters, random_state=seed, n_init=n_init).fit_predict(x)
    return float(adjusted_rand_score(labels, predicted))

