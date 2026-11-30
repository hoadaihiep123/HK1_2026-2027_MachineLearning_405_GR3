"""Hierarchical clustering and DBSCAN helpers."""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.neighbors import NearestNeighbors


def fit_hierarchical(X: np.ndarray, k: int, linkage_method: str = "ward") -> np.ndarray:
    model = AgglomerativeClustering(n_clusters=k, linkage=linkage_method)
    return model.fit_predict(X)


def linkage_matrix(X: np.ndarray, method: str = "ward") -> np.ndarray:
    """SciPy linkage matrix for dendrograms (X must be scaled, euclidean metric)."""
    return linkage(X, method=method)


def plot_dendrogram(X: np.ndarray, ax, method: str = "ward", p: int = 30):
    """Draw a truncated dendrogram on `ax`; return (linkage_matrix, ax)."""
    Z = linkage_matrix(X, method)
    dendrogram(Z, truncate_mode="lastp", p=p, ax=ax)
    return Z, ax


def fit_dbscan(X: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)


def k_distance(X: np.ndarray, k: int = 5) -> np.ndarray:
    """Distance to the k-th nearest neighbor for every point, sorted ascending."""
    nn = NearestNeighbors(n_neighbors=k).fit(X)
    d, _ = nn.kneighbors(X)
    return np.sort(d[:, -1])


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    X = np.vstack([rng.normal(0, 0.5, (50, 3)), rng.normal(4, 0.5, (50, 3))])
    labels = fit_hierarchical(X, 2)
    assert len(set(labels)) == 2
    Z = linkage_matrix(X)
    assert Z.shape == (99, 4)
    dbs = fit_dbscan(X, eps=1.0, min_samples=5)
    assert len(dbs) == len(X)
    kd = k_distance(X, k=5)
    assert kd.shape == (100,) and kd[0] <= kd[-1]
    print("hierarchical_dbscan self-check OK")
