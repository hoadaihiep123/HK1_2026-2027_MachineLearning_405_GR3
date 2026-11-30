"""Model definitions: MLP for regression and three baselines."""
from __future__ import annotations

import tensorflow as tf
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Input

from .config import HIDDEN_UNITS, RANDOM_STATE


def build_mlp(
    n_features: int,
    hidden: tuple[int, ...] = HIDDEN_UNITS,
    seed: int = RANDOM_STATE,
) -> Sequential:
    """Build 13 -> 32 -> 16 -> 1 MLP with Adam and MSE loss."""
    tf.keras.utils.set_random_seed(seed)

    layers = [Input(shape=(n_features,), name="input")]
    for i, units in enumerate(hidden, start=1):
        layers.append(Dense(units, activation="relu", name=f"hidden_{i}"))
    layers.append(Dense(1, name="output"))  # linear output for regression

    model = Sequential(layers, name="mlp_house_price")
    model.compile(
        optimizer="adam",
        loss="mean_squared_error",
        metrics=["mse", "mae"],
    )
    return model


def baseline_models(seed: int = RANDOM_STATE) -> dict:
    """The three reference regressors used in the comparison."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=seed),
        "Random Forest": RandomForestRegressor(random_state=seed, n_jobs=-1),
    }


if __name__ == "__main__":
    model = build_mlp(13)
    assert model.count_params() == 993
    assert set(baseline_models()) == {"Linear Regression", "Decision Tree", "Random Forest"}
    print("models self-check OK")
