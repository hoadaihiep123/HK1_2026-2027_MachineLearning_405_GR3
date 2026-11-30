"""K-Medoids: scikit-learn-extra when it imports, local PAM otherwise."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from .config import RANDOM_STATE


@dataclass
class KMedoidsResult:
    labels_: np.ndarray
    medoid_indices_: np.ndarray
    cluster_centers_: np.ndarray
    inertia_: float
    engine: str


def pam(
    X: np.ndarray,
    k: int,
    max_iter: int = 100,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Partitioning Around Medoids (BUILD + SWAP). O(k * n^2) per swap pass.

    Only intended for the 200-row lab dataset; scikit-learn-extra is preferred.
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    if not 1 <= k < n:
        raise ValueError(f"k must be in [1, {n - 1}], got {k}")

    dist = cdist(X, X)
    rng = np.random.default_rng(random_state)

    # BUILD: greedily add the point that cuts total distance the most.
    medoids = [int(rng.integers(n))]
    while len(medoids) < k:
        best_cost, best = np.inf, None
        for cand in range(n):
            if cand in medoids:
                continue
            cost = dist[:, medoids + [cand]].min(axis=1).sum()
            if cost < best_cost:
                best_cost, best = cost, cand
        medoids.append(best)

    labels = dist[:, medoids].argmin(axis=1)
    cost = float(dist[np.arange(n), labels].sum())

    # SWAP: move to the best improving medoid/non-medoid exchange.
    for _ in range(max_iter):
        best_cost, best_swap, best_labels = cost, None, labels
        for i in range(k):
            for cand in range(n):
                if cand in medoids:
                    continue
                trial = medoids.copy()
                trial[i] = cand
                trial_labels = dist[:, trial].argmin(axis=1)
                trial_cost = float(dist[np.arange(n), trial_labels].sum())
                if trial_cost < best_cost - 1e-12:
                    best_cost, best_swap, best_labels = trial_cost, (i, cand), trial_labels
        if best_swap is None:
            break
        medoids[best_swap[0]] = best_swap[1]
        labels, cost = best_labels, best_cost

    return np.array(medoids), labels, cost


def fit_kmedoids(
    X: np.ndarray,
    k: int,
    random_state: int = RANDOM_STATE,
) -> KMedoidsResult:
    """Fit K-Medoids with scikit-learn-extra, falling back to local PAM."""
    X = np.asarray(X, dtype=float)
    try:
        from sklearn_extra.cluster import KMedoids
    except ImportError:
        medoids, labels, inertia = pam(X, k, random_state=random_state)
        return KMedoidsResult(labels, medoids, X[medoids], inertia, "pam-fallback")

    model = KMedoids(n_clusters=k, method="pam", random_state=random_state).fit(X)
    return KMedoidsResult(
        labels_=model.labels_,
        medoid_indices_=np.asarray(model.medoid_indices_),
        cluster_centers_=model.cluster_centers_,
        inertia_=float(model.inertia_),
        engine="sklearn-extra",
    )


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.1, (30, 2)), rng.normal(5, 0.1, (30, 2))])
    result = fit_kmedoids(X, 2)
    assert len(set(result.labels_)) == 2
    assert len(result.medoid_indices_) == 2 and result.medoid_indices_.max() < len(X)
    assert np.allclose(result.cluster_centers_, X[result.medoid_indices_])
    assert result.labels_[0] != result.labels_[-1]
    print(f"kmedoids self-check OK (engine={result.engine}, inertia={result.inertia_:.4f})")
