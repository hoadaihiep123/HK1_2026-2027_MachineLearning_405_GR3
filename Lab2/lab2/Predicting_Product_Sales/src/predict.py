"""Dựng đặc trưng từ lịch sử thực, không bắt người dùng tự nhập lag."""
import joblib
import numpy as np
import pandas as pd
from src.config import ROOT, FEATURES


def build_inputs(requests, history):
    if not {'StockCode', 'Date'}.issubset(requests.columns):
        raise ValueError('CSV phải có hai cột StockCode và Date (YYYY-MM-DD).')
    if requests.empty or len(requests) > 10000:
        raise ValueError('Cần từ 1 đến 10.000 dòng.')
    requests = requests.copy()
    requests['StockCode'] = requests.StockCode.astype(str).str.strip()
    requests['Date'] = pd.to_datetime(requests.Date, errors='coerce', format='%Y-%m-%d')
    if requests[['StockCode','Date']].isna().any().any():
        raise ValueError('Mã sản phẩm hoặc ngày không hợp lệ.')
    history = history.copy(); history['Date'] = pd.to_datetime(history.Date)
    rows = []
    for request in requests.itertuples():
        product = history[history.StockCode.astype(str).eq(request.StockCode)].sort_values('Date')
        if product.empty:
            raise ValueError(f'Sản phẩm {request.StockCode} nằm ngoài danh mục đã huấn luyện.')
        if request.Date > product.Date.max() + pd.Timedelta(days=1):
            raise ValueError('Chỉ dự đoán trước một ngày; cần cập nhật lịch sử thực cho ngày xa hơn.')
        past = product[product.Date < request.Date]
        if len(past) < 28:
            raise ValueError('Cần ít nhất 28 ngày lịch sử trước ngày dự đoán.')
        price = past.ObservedPrice.dropna()
        rows.append({'StockCode': request.StockCode, 'Date': request.Date,
                     'PriceHistory': price.iloc[-1] if len(price) else np.nan,
                     'Lag1': past.UnitsSold.iloc[-1], 'Lag7': past.UnitsSold.iloc[-7],
                     'Mean7': past.UnitsSold.iloc[-7:].mean(), 'Mean28': past.UnitsSold.iloc[-28:].mean()})
    return pd.DataFrame(rows)[FEATURES]


def predict_batch(requests):
    history = pd.read_csv(ROOT / 'data/processed/history.csv', dtype={'StockCode':str})
    features = build_inputs(requests, history)
    # Chỉ tải artifact do chính dự án tạo; joblib không an toàn với tệp lạ.
    model = joblib.load(ROOT / 'models/best_model.joblib')
    output = requests[['StockCode', 'Date']].copy()
    output['PredictedUnits'] = model.predict(features)
    return output
