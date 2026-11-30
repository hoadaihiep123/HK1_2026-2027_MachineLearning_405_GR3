import json
import joblib
import numpy as np
import pandas as pd
import pytest
from src.config import ROOT, FEATURES
from src.predict import predict_batch, build_inputs
from src.train import date_splits


@pytest.fixture
def history():
    return pd.read_csv(ROOT / 'data/processed/history.csv', parse_dates=['Date'], dtype={'StockCode':str})


def test_date_folds_and_holdout():
    sales = pd.read_csv(ROOT / 'data/processed/sales.csv', parse_dates=['Date'])
    info = json.loads((ROOT / 'results/best_model_info.json').read_text())
    train = sales[sales.Date <= info['train_end']].reset_index(drop=True)
    for left,right in date_splits(train):
        assert train.iloc[left].Date.max() < train.iloc[right].Date.min()
        assert not set(train.iloc[left].Date) & set(train.iloc[right].Date)
    assert pd.Timestamp(info['train_end']) < pd.Timestamp(info['test_start'])


def test_feature_generation_matches_inference(history):
    sales = pd.read_csv(ROOT / 'data/processed/sales.csv', parse_dates=['Date'], dtype={'StockCode':str})
    chosen = sales.iloc[[0, len(sales)//2, len(sales)-1]]
    built = build_inputs(chosen[['StockCode','Date']].assign(Date=lambda d:d.Date.dt.strftime('%Y-%m-%d')), history)
    for column in ['Lag1','Lag7','Mean7','Mean28','PriceHistory']:
        np.testing.assert_allclose(built[column], chosen[column], equal_nan=True)


def test_future_changes_do_not_change_features(history):
    date = history.Date.min()+pd.Timedelta(days=100)
    request = pd.DataFrame({'StockCode':[history.StockCode.iloc[0]],'Date':[str(date.date())]})
    original = build_inputs(request,history)
    modified = history.copy()
    modified.loc[modified.Date >= date,['UnitsSold','ObservedPrice']] = 999999
    pd.testing.assert_frame_equal(original,build_inputs(request,modified))


def test_single_batch_and_model_roundtrip(history, tmp_path):
    template = pd.read_csv(ROOT / 'data/processed/prediction_template.csv',dtype={'StockCode':str})
    output = predict_batch(template)
    assert len(output) == len(template) and np.isfinite(output.PredictedUnits).all()
    single = predict_batch(template.iloc[[0]])
    assert single.PredictedUnits.iloc[0] == pytest.approx(output.PredictedUnits.iloc[0])
    model = joblib.load(ROOT / 'models/best_model.joblib')
    joblib.dump(model,tmp_path/'model.joblib')
    features = build_inputs(template,history)
    np.testing.assert_allclose(model.predict(features),joblib.load(tmp_path/'model.joblib').predict(features))


@pytest.mark.parametrize('data', [pd.DataFrame({'bad':[1]}), pd.DataFrame({'StockCode':['NO_SUCH_PRODUCT'],'Date':['2011-07-01']}),
                                       pd.DataFrame({'StockCode':['85123A'],'Date':['bad-date']}),
                                       pd.DataFrame({'StockCode':['85123A'],'Date':['2030-01-01']}),
                                       pd.DataFrame({'StockCode':[],'Date':[]})])
def test_invalid_input(data):
    with pytest.raises(ValueError): predict_batch(data)


def test_preprocessor_fitted_only_on_train():
    from sklearn.base import clone
    from src.preprocessing import make_preprocessor
    from src.feature_engineering import CalendarFeatures
    from src.config import NUMERIC
    sales = pd.read_csv(ROOT / 'data/processed/sales.csv',parse_dates=['Date'],dtype={'StockCode':str})
    info = json.loads((ROOT / 'results/best_model_info.json').read_text())
    train = sales[sales.Date <= info['train_end']][FEATURES]
    model = joblib.load(ROOT / 'models/best_model.joblib')
    expected = make_preprocessor().fit(CalendarFeatures().transform(train))
    actual = model.named_steps['preprocess']
    np.testing.assert_allclose(actual.named_transformers_['numeric'].named_steps['scale'].mean_,
                               expected.named_transformers_['numeric'].named_steps['scale'].mean_)


def test_streamlit_pages_and_prediction():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
    assert not app.exception
    for page in ['Phân tích dữ liệu','So sánh mô hình','Dự đoán doanh số','Dự đoán hàng loạt','Giới thiệu thuật toán']:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, page
        if page == 'Dự đoán doanh số':
            app.button[0].click().run()
            assert not app.exception and len(app.metric) == 1
