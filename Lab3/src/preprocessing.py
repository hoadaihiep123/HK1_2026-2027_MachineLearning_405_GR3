"""Customer cleaning and feature scaling."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

from .config import MAIN_FEATURES

FEATURE_COLS = ["age", "annual_income", "spending_score"]


def clean_customers(df: pd.DataFrame) -> pd.DataFrame:
    """Canonical frame from `load_customers`: dtypes, whitespace, impute, dedupe."""
    df = df.copy()
    df["gender"] = df["gender"].astype(str).str.strip().str.title().astype("category")
    for col in FEATURE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    n_missing = int(df[FEATURE_COLS].isna().sum().sum())
    if n_missing:  # expected 0 for Mall Customers; keep the rule for safety
        df[FEATURE_COLS] = df[FEATURE_COLS].fillna(df[FEATURE_COLS].median())
    df = df.drop_duplicates(subset=["customer_id"], keep="first")
    df = df.drop_duplicates(keep="first")
    df["customer_id"] = df["customer_id"].astype(int)
    return df.reset_index(drop=True)


def add_gender_flag(df: pd.DataFrame) -> pd.DataFrame:
    """0/1 `gender_male` column for the sensitivity analysis only."""
    df = df.copy()
    df["gender_male"] = (df["gender"].astype(str).str.lower() == "male").astype(int)
    return df


def scale_features(
    df: pd.DataFrame,
    method: str = "standard",
    features: list[str] | None = None,
) -> tuple[np.ndarray, object, list[str]]:
    """Return (X_scaled, scaler, feature_names). `method`: "standard" or "robust"."""
    features = list(features if features is not None else MAIN_FEATURES)
    scaler = StandardScaler() if method == "standard" else RobustScaler()
    X = scaler.fit_transform(df[features].to_numpy(dtype=float))
    return X, scaler, features


if __name__ == "__main__":
    from .data_loader import load_customers

    raw = load_customers()
    df = clean_customers(raw)
    assert df.shape == (200, 5) and df["customer_id"].is_unique
    assert not df[FEATURE_COLS].isna().any().any()
    X, scaler, names = scale_features(df)
    assert X.shape == (200, 3) and names == MAIN_FEATURES
    assert np.allclose(X.mean(0), 0, atol=1e-8) and np.allclose(X.std(0), 1, atol=1e-8)
    Xg, _, names_g = scale_features(add_gender_flag(df), features=MAIN_FEATURES + ["gender_male"])
    assert Xg.shape == (200, 4) and names_g[-1] == "gender_male"
    print("preprocessing self-check OK")
