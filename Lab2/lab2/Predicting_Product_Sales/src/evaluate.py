import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.config import ROOT


def metrics(y, predicted):
    return {'MAE': mean_absolute_error(y, predicted), 'MSE': mean_squared_error(y, predicted),
            'RMSE': np.sqrt(mean_squared_error(y, predicted)), 'R2': r2_score(y, predicted)}


def save_figure(name):
    plt.tight_layout()
    plt.savefig(ROOT / 'results/figures' / f'{name}.png', dpi=150)
    plt.close()


def plot_results(train, comparison, predictions, importance):
    (ROOT / 'results/figures').mkdir(parents=True, exist_ok=True)
    sns.set_theme(style='whitegrid')
    for column in ['UnitsSold', 'PriceHistory']:
        plt.figure(figsize=(8, 4)); sns.histplot(train[column], bins=50)
        save_figure(f'distribution_{column}')
    plt.figure(figsize=(9, 4)); train.groupby('StockCode').UnitsSold.sum().plot.bar()
    save_figure('sales_by_product')
    plt.figure(figsize=(10, 4)); train.groupby('Date').UnitsSold.sum().plot()
    save_figure('sales_over_time')
    plt.figure(figsize=(8, 4)); train.groupby(train.Date.dt.month).UnitsSold.mean().plot.bar()
    save_figure('sales_by_month')
    plt.figure(figsize=(8, 4)); sns.scatterplot(data=train, x='PriceHistory', y='UnitsSold', alpha=.25)
    save_figure('price_sales')
    plt.figure(figsize=(9, 4)); sns.boxplot(data=train[['UnitsSold', 'Lag1', 'Mean7']])
    save_figure('outliers')
    plt.figure(figsize=(9, 7)); sns.heatmap(train.select_dtypes('number').corr(), annot=True, fmt='.2f', cmap='coolwarm')
    save_figure('correlation')
    for measure in ['MAE', 'MSE', 'RMSE', 'R2']:
        plt.figure(figsize=(10, 4)); sns.barplot(data=comparison, x='Model', y=measure)
        plt.xticks(rotation=15); save_figure(f'comparison_{measure}')
    plt.figure(figsize=(6, 6)); plt.scatter(predictions.Actual, predictions.Predicted, alpha=.3)
    limits = [min(predictions.Actual.min(), predictions.Predicted.min()), max(predictions.Actual.max(), predictions.Predicted.max())]
    plt.plot(limits, limits, 'r--'); plt.xlabel('Actual'); plt.ylabel('Predicted'); save_figure('actual_predicted')
    plt.figure(figsize=(8, 4)); plt.scatter(predictions.Predicted, predictions.Actual-predictions.Predicted, alpha=.3)
    plt.axhline(0, color='red'); plt.xlabel('Predicted'); plt.ylabel('Residual'); save_figure('residual')
    plt.figure(figsize=(8, 5)); sns.barplot(data=importance.head(12), x='Importance', y='Feature')
    save_figure('feature_importance')
