"""K-Means helpers: fitting, k-selection table, cluster profiling."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .config import K_RANGE, RANDOM_STATE
from .evaluation import evaluate_clustering


def fit_kmeans(X: np.ndarray, k: int, random_state: int = RANDOM_STATE) -> KMeans:
    return KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)


def elbow_silhouette(X: np.ndarray, k_range=K_RANGE) -> pd.DataFrame:
    """One row per k: inertia, silhouette, DBI, CH, min cluster share."""
    rows = []
    for k in k_range:
        model = fit_kmeans(X, int(k))
        m = evaluate_clustering(X, model.labels_, inertia=model.inertia_)
        sizes = np.bincount(model.labels_, minlength=int(k))
        rows.append(
            {
                "k": int(k),
                "inertia": m["inertia"],
                "silhouette": m["silhouette"],
                "davies_bouldin": m["davies_bouldin"],
                "calinski_harabasz": m["calinski_harabasz"],
                "min_cluster_pct": float(sizes.min() / len(X) * 100),
            }
        )
    return pd.DataFrame(rows)


def profile_clusters(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Cluster profile in ORIGINAL units. `df` = clean frame, same row order as labels."""
    return (
        df.assign(cluster=labels)
        .groupby("cluster")
        .agg(
            size=("customer_id", "size"),
            age_mean=("age", "mean"),
            income_mean=("annual_income", "mean"),
            spending_mean=("spending_score", "mean"),
            age_median=("age", "median"),
            income_median=("annual_income", "median"),
            spending_median=("spending_score", "median"),
            male_pct=("gender", lambda s: (s.astype(str).str.lower() == "male").mean() * 100),
        )
        .round(2)
    )


if __name__ == "__main__":
    from .data_loader import load_customers
    from .preprocessing import clean_customers, scale_features

    df = clean_customers(load_customers())
    X, _, _ = scale_features(df)
    tab = elbow_silhouette(X)
    assert tab["k"].tolist() == list(K_RANGE)
    assert tab.drop(columns="k").notna().all().all()
    prof = profile_clusters(df, fit_kmeans(X, 5).labels_)
    assert prof["size"].sum() == 200 and prof.index.is_unique
    print("kmeans self-check OK")
