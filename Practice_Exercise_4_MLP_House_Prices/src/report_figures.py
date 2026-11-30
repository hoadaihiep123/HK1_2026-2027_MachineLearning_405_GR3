"""Figures and tables used only by the LaTeX report (EDA + diagnostics)."""
from __future__ import annotations

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.metrics import r2_score

from .config import FIGURES_DIR, MODELS_DIR, TABLES_DIR
from .data_loader import load_boston_housing, prepare_data

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

COLORS = {
    "MLP": "#3498db",
    "Linear Regression": "#e67e22",
    "Decision Tree": "#95a5a6",
    "Random Forest": "#2ecc71",
}


def eda_target(y: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [3, 1]})
    sns.histplot(y, bins=30, kde=True, color="#3498db", ax=axes[0], edgecolor="white")
    axes[0].axvline(np.mean(y), color="#e74c3c", ls="--", lw=1.5,
                    label=f"Trung bình = {np.mean(y):.2f}")
    axes[0].axvline(np.median(y), color="#2c3e50", ls=":", lw=1.5,
                    label=f"Trung vị = {np.median(y):.2f}")
    axes[0].set_xlabel("MEDV — giá nhà trung vị (nghìn USD)")
    axes[0].set_ylabel("Số quan sát")
    axes[0].set_title("Phân phối biến mục tiêu MEDV")
    axes[0].legend(frameon=False)
    axes[0].annotate(f"Chặn trần 50: {(y == 50).sum()} mẫu",
                     xy=(50, 8), xytext=(40, 45), fontsize=9,
                     arrowprops=dict(arrowstyle="->", color="#7f8c8d"))

    sns.boxplot(y=y, ax=axes[1], color="#aed6f1", width=0.35)
    axes[1].set_ylabel("")
    axes[1].set_title("Boxplot MEDV")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig04_eda_target.png")
    plt.close(fig)


def eda_correlation(df: pd.DataFrame) -> None:
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(9.2, 8))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", annot_kws={"size": 6.3},
                cmap="RdBu_r", vmin=-1, vmax=1, square=True, linewidths=0.4,
                cbar_kws={"shrink": 0.75, "label": "Hệ số tương quan Pearson"}, ax=ax)
    ax.set_title("Ma trận tương quan giữa 13 đặc trưng và MEDV")
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig05_eda_correlation.png")
    plt.close(fig)


def eda_relationships(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, col, color in zip(axes, ["RM", "LSTAT"], ["#2ecc71", "#e74c3c"]):
        r = df[col].corr(df["MEDV"])
        sns.regplot(data=df, x=col, y="MEDV", ax=ax, scatter_kws={"alpha": 0.45, "s": 18},
                    line_kws={"color": color, "lw": 2})
        ax.set_title(f"{col} và MEDV (r = {r:.3f})")
        ax.set_xlabel({"RM": "Số phòng trung bình (RM)",
                       "LSTAT": "% dân số thu nhập thấp (LSTAT)"}[col])
        ax.set_ylabel("MEDV (nghìn USD)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig06_eda_relationships.png")
    plt.close(fig)


def feature_importance(feature_names: list[str]) -> None:
    rf = joblib.load(MODELS_DIR / "random_forest.joblib")
    imp = pd.Series(rf.feature_importances_, index=feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bars = ax.barh(imp.index, imp.values, color="#2ecc71", edgecolor="black", linewidth=0.5)
    ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
    ax.set_xlabel("Mức giảm impurity trung bình (chuẩn hóa)")
    ax.set_title("Độ quan trọng đặc trưng của Random Forest")
    ax.set_xlim(0, imp.max() * 1.18)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig07_feature_importance.png")
    plt.close(fig)


def _load_predictions() -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    data = prepare_data()
    X_test, y_test = data["X_test"], data["y_test"]
    import tensorflow as tf
    mlp = tf.keras.models.load_model(MODELS_DIR / "mlp_house_price.keras")
    preds = {"MLP": mlp.predict(X_test, verbose=0).ravel()}
    for name, slug in [("Linear Regression", "linear_regression"),
                       ("Decision Tree", "decision_tree"),
                       ("Random Forest", "random_forest")]:
        preds[name] = joblib.load(MODELS_DIR / f"{slug}.joblib").predict(X_test)
    return preds, y_test, data["X_test"]


def residuals(y_test: np.ndarray, y_pred: np.ndarray) -> None:
    res = y_test - y_pred
    rmse = float(np.sqrt(np.mean(res ** 2)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(y_pred, res, alpha=0.55, s=22, color="#3498db", edgecolors="k", linewidths=0.3)
    axes[0].axhline(0, color="black", lw=1)
    axes[0].axhline(rmse, color="#e74c3c", ls="--", lw=1, label=f"+RMSE = {rmse:.2f}")
    axes[0].axhline(-rmse, color="#e74c3c", ls="--", lw=1, label=f"−RMSE = {rmse:.2f}")
    axes[0].set_xlabel("Giá dự đoán (nghìn USD)")
    axes[0].set_ylabel("Phần dư (Actual − Predicted)")
    axes[0].set_title("Phần dư theo giá dự đoán — MLP")
    axes[0].legend(frameon=False, fontsize=9)

    sns.histplot(res, bins=22, kde=True, color="#3498db", ax=axes[1], edgecolor="white")
    axes[1].axvline(0, color="black", lw=1)
    axes[1].set_xlabel("Phần dư (nghìn USD)")
    axes[1].set_ylabel("Số quan sát")
    axes[1].set_title(f"Phân phối phần dư (trung bình = {res.mean():.2f})")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig08_residuals.png")
    plt.close(fig)


def cv_r2() -> None:
    folds = pd.read_csv(TABLES_DIR / "table03_kfold_folds.csv")
    order = ["Random Forest", "MLP", "Linear Regression", "Decision Tree"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.5, 1]})
    for name in order:
        sub = folds[folds["Model"] == name].sort_values("Fold")
        axes[0].plot(sub["Fold"], sub["r2"], marker="o", lw=1.8, ms=5,
                     color=COLORS[name], label=name)
    axes[0].set_xticks([1, 2, 3, 4, 5])
    axes[0].set_xlabel("Fold")
    axes[0].set_ylabel("R² trên fold validation")
    axes[0].set_title("R² theo từng fold (5-fold CV)")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(alpha=0.3)

    summary = folds.groupby("Model")["r2"].agg(["mean", "std"]).loc[order]
    bars = axes[1].bar(summary.index, summary["mean"], yerr=summary["std"], capsize=5,
                       color=[COLORS[m] for m in summary.index], edgecolor="black", linewidth=0.6)
    axes[1].bar_label(bars, fmt="%.3f", padding=6, fontsize=8.5)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("R² trung bình ± độ lệch chuẩn")
    axes[1].set_title("Tổng hợp 5 fold")
    axes[1].tick_params(axis="x", rotation=18, labelsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig09_cv_r2.png")
    plt.close(fig)


def predictions_grid(preds: dict[str, np.ndarray], y_test: np.ndarray) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.4), sharex=True, sharey=True)
    lims = [min(y_test.min(), *(p.min() for p in preds.values())),
            max(y_test.max(), *(p.max() for p in preds.values()))]
    for ax, (name, pred) in zip(axes.ravel(), preds.items()):
        r2 = r2_score(y_test, pred)
        ax.scatter(y_test, pred, alpha=0.5, s=20, color=COLORS[name], edgecolors="k", linewidths=0.3)
        ax.plot(lims, lims, "r--", lw=1.3)
        ax.set_title(f"{name} — R² = {r2:.4f}")
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.grid(alpha=0.25)
    for ax in axes[-1]:
        ax.set_xlabel("Giá thực tế (nghìn USD)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Giá dự đoán (nghìn USD)")
    fig.suptitle("Actual vs Predicted trên tập test (102 mẫu)", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig10_predictions_grid.png")
    plt.close(fig)


def error_boxplot(preds: dict[str, np.ndarray], y_test: np.ndarray) -> None:
    order = ["Random Forest", "MLP", "Decision Tree", "Linear Regression"]
    df = pd.DataFrame({name: np.abs(y_test - preds[name]) for name in order})
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    sns.boxplot(data=df, ax=ax, palette=[COLORS[m] for m in order], width=0.5,
                showfliers=True, flierprops={"marker": "o", "ms": 3})
    ax.set_ylabel("Sai số tuyệt đối |y − ŷ| (nghìn USD)")
    ax.set_title("Phân bố sai số tuyệt đối trên tập test")
    ax.tick_params(axis="x", rotation=12)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig11_error_boxplot.png")
    plt.close(fig)


def descriptive_table(df: pd.DataFrame) -> None:
    desc = df.describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
    desc.columns = ["Trung bình", "Độ lệch chuẩn", "Nhỏ nhất", "Q1", "Trung vị", "Q3", "Lớn nhất"]
    desc.round(3).to_csv(TABLES_DIR / "table05_descriptive_stats.csv", encoding="utf-8-sig")


def main() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams["font.family"] = "Times New Roman"
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    X, y, _ = load_boston_housing()
    df = X.copy()
    df["MEDV"] = y
    descriptive_table(df)
    eda_target(y)
    eda_correlation(df)
    eda_relationships(df)
    feature_importance(list(X.columns))

    preds, y_test, _ = _load_predictions()
    print("R² kiểm tra:", {k: round(r2_score(y_test, v), 4) for k, v in preds.items()})
    residuals(y_test, preds["MLP"])
    cv_r2()
    predictions_grid(preds, y_test)
    error_boxplot(preds, y_test)
    print("Đã lưu hình vào", FIGURES_DIR)


if __name__ == "__main__":
    main()
