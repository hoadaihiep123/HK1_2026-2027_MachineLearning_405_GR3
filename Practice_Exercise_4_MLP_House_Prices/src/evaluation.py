"""Regression metrics shared by the training pipeline."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """MSE, RMSE, MAE and R² in one dictionary."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


if __name__ == "__main__":
    y = np.array([1.0, 2.0, 3.0])
    metrics = regression_metrics(y, y)
    assert metrics == {"mse": 0.0, "rmse": 0.0, "mae": 0.0, "r2": 1.0}
    print("evaluation self-check OK")
