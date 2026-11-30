"""Clustering metrics shared by every model notebook."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from .config import RANDOM_STATE


def evaluate_clustering(
    X: np.ndarray,
    labels: np.ndarray,
    inertia: float | None = None,
    sample_size: int | None = None,
    random_state: int = RANDOM_STATE,
) -> dict[str, float]:
    """Compute silhouette / DBI / CH (+ inertia when given).

    DBSCAN noise (-1) is excluded; if fewer than 2 clusters remain, metrics are NaN.
    """
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    mask = labels != -1
    Xc, lc = X[mask], labels[mask]
    n_clusters = len(set(lc))
    result: dict[str, float] = {
        "n_clusters": n_clusters,
        "noise_pct": float((labels == -1).mean() * 100),
        "silhouette": np.nan,
        "davies_bouldin": np.nan,
        "calinski_harabasz": np.nan,
        "inertia": np.nan if inertia is None else float(inertia),
    }
    if n_clusters >= 2 and len(lc) > n_clusters:
        result["silhouette"] = float(
            silhouette_score(Xc, lc, sample_size=sample_size, random_state=random_state)
        )
        result["davies_bouldin"] = float(davies_bouldin_score(Xc, lc))
        result["calinski_harabasz"] = float(calinski_harabasz_score(Xc, lc))
    return result


def adjusted_rand(labels_a: np.ndarray, labels_b: np.ndarray) -> float:
    """ARI between two labelings (does not need ground truth)."""
    return float(adjusted_rand_score(labels_a, labels_b))


if __name__ == "__main__":
    rng = np.random.default_rng(RANDOM_STATE)
    X = np.vstack([rng.normal(0, 0.5, (50, 3)), rng.normal(4, 0.5, (50, 3))])
    y = np.array([0] * 50 + [1] * 50)
    m = evaluate_clustering(X, y)
    assert m["n_clusters"] == 2 and m["noise_pct"] == 0
    assert m["silhouette"] > 0.5
    m_noise = evaluate_clustering(X, np.array([-1] * 5 + [0] * 45 + [1] * 50))
    assert m_noise["noise_pct"] == 5.0
    assert np.isnan(evaluate_clustering(X, np.zeros(100))["silhouette"])
    assert 0 <= adjusted_rand(y, y) <= 1
    print("evaluation self-check OK")
