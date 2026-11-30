"""Load Boston Housing with fallbacks and prepare the train/test split."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing, fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import BOSTON_RAW, RANDOM_STATE, TARGET, TEST_SIZE

MIRROR_URL = "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv"


def _save_cache(X: pd.DataFrame, y: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([X, pd.Series(y, name=TARGET)], axis=1).to_csv(path, index=False)


def load_boston_housing(path: Path = BOSTON_RAW):
    """Return (X, y, source): local cache -> OpenML -> GitHub mirror -> California."""
    if path.exists():
        df = pd.read_csv(path)
        y = df.pop(TARGET).to_numpy(dtype=float)
        return df.astype(float), y, "Boston Housing (local cache)"

    try:
        bunch = fetch_openml(name="boston", version=1, as_frame=True)
        X = bunch.data.astype(float)
        y = np.asarray(bunch.target, dtype=float).ravel()
        _save_cache(X, y, path)
        return X, y, "Boston Housing (OpenML)"
    except Exception as exc:
        print(f"[Cảnh báo] OpenML lỗi: {exc}")

    try:
        df = pd.read_csv(MIRROR_URL)
        y = df.pop("medv").to_numpy(dtype=float)
        df.columns = [c.upper() for c in df.columns]
        X = df.astype(float)
        _save_cache(X, y, path)
        return X, y, "Boston Housing (GitHub mirror)"
    except Exception as exc:
        print(f"[Cảnh báo] GitHub mirror lỗi: {exc}")

    print("[Cảnh báo] Dùng California Housing (đơn vị: 100 nghìn USD).")
    bunch = fetch_california_housing(as_frame=True)
    return (
        bunch.data.astype(float),
        bunch.target.to_numpy(dtype=float),
        "California Housing (fallback)",
    )


def prepare_data(test_size: float = TEST_SIZE, seed: int = RANDOM_STATE) -> dict:
    """Split 80/20 and standardize; the scaler is fit on train only."""
    X, y, source = load_boston_housing()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return {
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "feature_names": list(X.columns),
        "source": source,
    }


if __name__ == "__main__":
    data = prepare_data()
    assert data["X_train"].shape == (404, 13)
    assert data["X_test"].shape == (102, 13)
    assert not np.isnan(data["X_train"]).any()
    assert abs(data["X_train"].mean(axis=0)).max() < 1e-9
    print(data["source"], data["X_train"].shape, data["X_test"].shape)
    print("data_loader self-check OK")
