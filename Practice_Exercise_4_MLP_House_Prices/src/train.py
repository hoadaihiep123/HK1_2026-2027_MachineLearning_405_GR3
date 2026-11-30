"""Train MLP + baselines on Boston Housing; save models, figures, tables and logs."""
from __future__ import annotations

import argparse
import time

import matplotlib
matplotlib.use("Agg")  # chạy không cần giao diện (server/CI)
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from .config import (
    BATCH_SIZE,
    EPOCHS,
    FIGURES_DIR,
    HIDDEN_UNITS,
    HISTORY_FILE,
    LOG_FILE,
    LOGS_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    TABLES_DIR,
    TEST_SIZE,
)
from .data_loader import load_boston_housing, prepare_data
from .evaluation import regression_metrics
from .models import baseline_models, build_mlp
from .run_logger import log_run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--cv", type=int, default=5, help="Số fold K-fold (0 = tắt)")
    return parser.parse_args()


def _save_learning_curves(history, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history["loss"], label="Train MSE", linewidth=2)
    axes[0].plot(history.history["val_loss"], label="Validation MSE", linewidth=2)
    axes[0].set_title("Learning Curve — MSE Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE (nghìn USD)²")
    axes[0].legend()

    axes[1].plot(history.history["mae"], label="Train MAE", linewidth=2)
    axes[1].plot(history.history["val_mae"], label="Validation MAE", linewidth=2)
    axes[1].set_title("Learning Curve — MAE")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE (nghìn USD)")
    axes[1].legend()

    fig.suptitle("Learning Curves của MLP (32 → 16 → 1)", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_scatter(y_test, y_pred, r2: float, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_test, y_pred, alpha=0.6, edgecolors="k", s=40, label="Dự đoán")

    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", linewidth=2, label="Lý tưởng (y = x)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Actual Prices (nghìn USD)")
    ax.set_ylabel("Predicted Prices (nghìn USD)")
    ax.set_title(f"Actual vs Predicted — MLP (R² = {r2:.4f})")
    ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_comparison(results_df: pd.DataFrame, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ["#2ecc71" if i == 0 else "#95a5a6" for i in range(len(results_df))]

    bars = axes[0].bar(results_df.index, results_df["R2 Test"], color=colors, edgecolor="black")
    axes[0].set_title("R² trên tập test (cao hơn = tốt hơn)")
    axes[0].set_ylim(0, 1.05)
    axes[0].bar_label(bars, fmt="%.4f", padding=3)
    axes[0].tick_params(axis="x", rotation=15)

    bars = axes[1].bar(results_df.index, results_df["MSE"], color=colors, edgecolor="black")
    axes[1].set_title("MSE trên tập test (thấp hơn = tốt hơn)")
    axes[1].bar_label(bars, fmt="%.2f", padding=3)
    axes[1].tick_params(axis="x", rotation=15)

    fig.suptitle("So sánh hiệu năng 4 mô hình", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_cross_validation(
    n_splits: int, seed: int, epochs: int, batch_size: int
) -> pd.DataFrame:
    """K-fold CV cho cả 4 mô hình; scaler được fit lại trên từng fold train."""
    X, y, source = load_boston_housing()
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_idx])
        X_val = scaler.transform(X[val_idx])
        y_train, y_val = y[train_idx], y[val_idx]

        models = {"MLP": build_mlp(X.shape[1], seed=seed), **baseline_models(seed=seed)}
        for name, model in models.items():
            started = time.perf_counter()
            if name == "MLP":
                model.fit(
                    X_train,
                    y_train,
                    epochs=epochs,
                    batch_size=batch_size,
                    validation_data=(X_val, y_val),
                    verbose=0,
                )
                pred = model.predict(X_val, verbose=0).ravel()
            else:
                model.fit(X_train, y_train)
                pred = model.predict(X_val)
            runtime = time.perf_counter() - started

            metrics = regression_metrics(y_val, pred)
            log_run(
                script="src/train.py",
                algorithm=name,
                params={
                    "fold": fold,
                    "n_splits": n_splits,
                    "epochs": epochs if name == "MLP" else None,
                },
                metrics=metrics,
                runtime_sec=runtime,
                dataset={
                    "name": source,
                    "n_samples": int(len(y)),
                    "n_features": int(X.shape[1]),
                    "seed": seed,
                },
            )
            rows.append({"Model": name, "Fold": fold, **metrics})

    folds_df = pd.DataFrame(rows)
    folds_df.round(6).to_csv(
        TABLES_DIR / "table03_kfold_folds.csv", index=False, encoding="utf-8-sig"
    )

    summary = (
        folds_df.groupby("Model")[["mse", "rmse", "mae", "r2"]]
        .agg(["mean", "std"])
        .round(4)
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index().sort_values("r2_mean", ascending=False)
    summary.to_csv(
        TABLES_DIR / "table04_kfold_summary.csv", index=False, encoding="utf-8-sig"
    )

    for _, row in summary.iterrows():
        log_run(
            script="src/train.py",
            algorithm=f"{row['Model']} ({n_splits}-fold CV)",
            params={
                "n_splits": n_splits,
                "epochs": epochs if row["Model"] == "MLP" else None,
            },
            metrics={k: float(v) for k, v in row.items() if k != "Model"},
            artifacts=[
                str(TABLES_DIR / "table03_kfold_folds.csv"),
                str(TABLES_DIR / "table04_kfold_summary.csv"),
            ],
            dataset={
                "name": source,
                "n_samples": int(len(y)),
                "n_features": int(X.shape[1]),
                "seed": seed,
            },
        )
    return summary


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    sns.set_theme(style="whitegrid")

    for folder in (FIGURES_DIR, TABLES_DIR, MODELS_DIR, LOGS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    data = prepare_data(test_size=args.test_size, seed=args.seed)
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]

    dataset_info = {
        "name": data["source"],
        "n_samples": int(len(y_train) + len(y_test)),
        "n_features": int(X_train.shape[1]),
        "test_size": args.test_size,
        "seed": args.seed,
    }

    scaler_path = MODELS_DIR / "scaler_standard.joblib"
    joblib.dump(data["scaler"], scaler_path)

    results = []

    # ---------- MLP ----------
    started = time.perf_counter()
    model = build_mlp(X_train.shape[1], seed=args.seed)
    history = model.fit(
        X_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_data=(X_test, y_test),
        verbose=0,
    )
    train_seconds = time.perf_counter() - started

    history_df = pd.DataFrame(history.history)
    history_df.index = range(1, len(history_df) + 1)
    history_df.index.name = "epoch"
    history_df.to_csv(HISTORY_FILE, encoding="utf-8-sig")
    _save_learning_curves(history, FIGURES_DIR / "fig01_learning_curves.png")

    y_pred = model.predict(X_test, verbose=0).ravel()
    y_pred_train = model.predict(X_train, verbose=0).ravel()
    mlp_metrics = regression_metrics(y_test, y_pred)
    mlp_metrics["r2_train"] = float(r2_score(y_train, y_pred_train))

    model_path = MODELS_DIR / "mlp_house_price.keras"
    model.save(model_path)

    sample = pd.DataFrame({"Actual": y_test[:10], "Predicted": y_pred[:10]})
    sample["Error"] = sample["Actual"] - sample["Predicted"]
    sample["Absolute Error"] = sample["Error"].abs()
    sample["Error (%)"] = sample["Absolute Error"] / sample["Actual"] * 100
    sample.round(3).to_csv(
        TABLES_DIR / "table01_mlp_sample_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    _save_scatter(y_test, y_pred, mlp_metrics["r2"], FIGURES_DIR / "fig02_actual_vs_predicted.png")

    results.append(
        {
            "Model": "MLP",
            "MSE": mlp_metrics["mse"],
            "RMSE": mlp_metrics["rmse"],
            "MAE": mlp_metrics["mae"],
            "R2 Test": mlp_metrics["r2"],
            "R2 Train": mlp_metrics["r2_train"],
        }
    )
    log_run(
        script="src/train.py",
        algorithm="MLP",
        params={
            "hidden_units": list(HIDDEN_UNITS),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "optimizer": "adam",
            "loss": "mean_squared_error",
        },
        metrics=mlp_metrics,
        runtime_sec=train_seconds,
        artifacts=[str(model_path), str(scaler_path), str(HISTORY_FILE)],
        dataset=dataset_info,
    )

    # ---------- Baselines ----------
    for name, regressor in baseline_models(seed=args.seed).items():
        started = time.perf_counter()
        regressor.fit(X_train, y_train)
        train_seconds = time.perf_counter() - started

        pred_test = regressor.predict(X_test)
        pred_train = regressor.predict(X_train)
        metrics = regression_metrics(y_test, pred_test)
        metrics["r2_train"] = float(r2_score(y_train, pred_train))

        slug = name.lower().replace(" ", "_")
        model_path = MODELS_DIR / f"{slug}.joblib"
        joblib.dump(regressor, model_path)

        results.append(
            {
                "Model": name,
                "MSE": metrics["mse"],
                "RMSE": metrics["rmse"],
                "MAE": metrics["mae"],
                "R2 Test": metrics["r2"],
                "R2 Train": metrics["r2_train"],
            }
        )

        params = {"model_class": type(regressor).__name__}
        if name != "Linear Regression":
            params["random_state"] = args.seed
        if name == "Random Forest":
            params["n_estimators"] = regressor.n_estimators

        log_run(
            script="src/train.py",
            algorithm=name,
            params=params,
            metrics=metrics,
            runtime_sec=train_seconds,
            artifacts=[str(model_path)],
            dataset=dataset_info,
        )

    results_df = (
        pd.DataFrame(results)
        .set_index("Model")
        .sort_values("R2 Test", ascending=False)
    )
    results_df.round(4).to_csv(
        TABLES_DIR / "table02_model_comparison.csv", encoding="utf-8-sig"
    )
    _save_comparison(results_df, FIGURES_DIR / "fig03_model_comparison.png")

    print(results_df.round(4).to_string())

    if args.cv >= 2:
        print(f"\nĐang chạy K-fold cross-validation ({args.cv} folds)...")
        cv_summary = run_cross_validation(args.cv, args.seed, args.epochs, args.batch_size)
        print(cv_summary.to_string(index=False))
        print(f"CV tables: {TABLES_DIR}")

    print(f"\nModels : {MODELS_DIR}")
    print(f"Logs   : {LOG_FILE}")
    print(f"History: {HISTORY_FILE}")


if __name__ == "__main__":
    main()
