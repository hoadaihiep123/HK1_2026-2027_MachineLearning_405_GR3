"""Chạy: python -m src.train. Chọn mô hình bằng CV trước khi xem test."""
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from src.config import ROOT, FEATURES
from src.data_loader import prepare_data
from src.feature_engineering import CalendarFeatures
from src.preprocessing import make_preprocessor
from src.evaluate import metrics, plot_results


def date_splits(frame, n_splits=3):
    dates = np.sort(frame.Date.unique())
    for left, right in TimeSeriesSplit(n_splits=n_splits).split(dates):
        train_idx = np.flatnonzero(frame.Date.isin(dates[left]))
        val_idx = np.flatnonzero(frame.Date.isin(dates[right]))
        assert frame.iloc[train_idx].Date.max() < frame.iloc[val_idx].Date.min()
        yield train_idx, val_idx


def main():
    frame = prepare_data()
    dates = np.sort(frame.Date.unique())
    cutoff = dates[int(len(dates)*.8)]
    train, test = frame[frame.Date < cutoff].copy(), frame[frame.Date >= cutoff].copy()
    X, y = train[FEATURES], train.UnitsSold
    candidates = {
        'Baseline mean': (DummyRegressor(), {}),
        'Linear Regression': (LinearRegression(), {'model__fit_intercept': [True, False]}),
        'Decision Tree': (DecisionTreeRegressor(random_state=42), {'model__max_depth': [4, 8], 'model__min_samples_leaf': [5, 15]}),
        'Random Forest': (RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1), {'model__max_depth': [6, 12], 'model__min_samples_leaf': [3, 10]}),
        'Gradient Boosting': (GradientBoostingRegressor(random_state=42), {'model__n_estimators': [80, 140], 'model__max_depth': [2, 3]})}
    fitted, rows, searches = {}, [], []
    for name, (model, grid) in candidates.items():
        print('Training:', name, flush=True)
        pipeline = Pipeline([('calendar', CalendarFeatures()), ('preprocess', make_preprocessor()), ('model', model)])
        search = GridSearchCV(pipeline, grid, scoring='neg_root_mean_squared_error',
                              cv=list(date_splits(train)), n_jobs=1, return_train_score=True, error_score='raise')
        started = time.perf_counter(); search.fit(X, y); elapsed = time.perf_counter()-started
        fitted[name] = search.best_estimator_
        rows.append({'Model': name, 'CV_RMSE': -search.best_score_,
                     'Train_RMSE': metrics(y, search.predict(X))['RMSE'],
                     'Seconds': elapsed, 'BestParams': json.dumps(search.best_params_)})
        results = pd.DataFrame(search.cv_results_); results['Model'] = name; searches.append(results)
    # Khóa lựa chọn trước khi đánh giá tập test.
    winner = min(rows, key=lambda row: row['CV_RMSE'])['Model']
    for row in rows:
        row.update(metrics(test.UnitsSold, fitted[row['Model']].predict(test[FEATURES])))
    comparison = pd.DataFrame(rows).sort_values('CV_RMSE')
    best = fitted[winner]
    predictions = test[['StockCode', 'Date', 'UnitsSold']].rename(columns={'UnitsSold':'Actual'})
    predictions['Predicted'] = best.predict(test[FEATURES])
    # Importance trên train: không dùng test để điều chỉnh đặc trưng.
    sample = train.sample(min(1200, len(train)), random_state=42)
    perm = permutation_importance(best, sample[FEATURES], sample.UnitsSold,
                                  n_repeats=3, random_state=42, scoring='neg_root_mean_squared_error')
    importance = pd.DataFrame({'Feature': FEATURES, 'Importance': perm.importances_mean}).sort_values('Importance', ascending=False)
    info = {'best_model': winner, 'selection_rule': 'Lowest mean validation RMSE, including baseline',
            'train_start': str(train.Date.min().date()), 'train_end': str(train.Date.max().date()),
            'test_start': str(test.Date.min().date()), 'test_end': str(test.Date.max().date()),
            'train_rows': len(train), 'test_rows': len(test), 'features': FEATURES,
            'metrics': comparison.set_index('Model').loc[winner].to_dict(),
            'evaluation_protocol': 'Rolling one-day-ahead; actual sales from prior test days become available each day. Not fixed-origin multi-day forecasting.',
            'prediction_policy': 'Raw regression output; negative predictions retained for honest metrics and flagged in UI.',
            'importance_note': 'Permutation importance on training sample; descriptive, not causal.'}
    (ROOT / 'models').mkdir(exist_ok=True)
    joblib.dump(best, ROOT / 'models/best_model.joblib')
    comparison.to_csv(ROOT / 'results/model_comparison.csv', index=False)
    pd.concat(searches).to_csv(ROOT / 'results/cv_results.csv', index=False)
    predictions.to_csv(ROOT / 'results/predictions.csv', index=False)
    importance.to_csv(ROOT / 'results/feature_importance.csv', index=False)
    (ROOT / 'results/best_model_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    train.describe().to_csv(ROOT / 'results/train_describe.csv')
    train[FEATURES].isna().sum().to_csv(ROOT / 'results/train_missing.csv')
    train[FEATURES].head(5).to_csv(ROOT / 'data/processed/feature_example.csv', index=False)
    test[['StockCode', 'Date']].head(5).to_csv(ROOT / 'data/processed/prediction_template.csv', index=False)
    plot_results(train, comparison, predictions, importance)
    print(comparison.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
