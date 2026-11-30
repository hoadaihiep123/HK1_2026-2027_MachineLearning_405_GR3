"""Tải bản gốc UCI, kiểm tra chất lượng và tạo bảng product-day."""
import hashlib
import json
import urllib.request
import zipfile
from io import BytesIO

import pandas as pd

from src.config import ROOT, RAW, DOWNLOAD, SOURCE


def download_data():
    RAW.parent.mkdir(parents=True, exist_ok=True)
    if not RAW.exists():
        with urllib.request.urlopen(DOWNLOAD, timeout=120) as response:
            archive = zipfile.ZipFile(BytesIO(response.read()))
        with archive.open('Online Retail.xlsx') as source:
            RAW.write_bytes(source.read())
    return RAW


def prepare_data(top_n=20):
    raw = pd.read_excel(download_data(), dtype={'StockCode': str, 'InvoiceNo': str})
    quality = {'raw_rows': len(raw), 'raw_columns': list(raw.columns),
               'missing': raw.isna().sum().to_dict(),
               'dtypes': raw.dtypes.astype(str).to_dict(),
               'exact_duplicates': int(raw.duplicated().sum())}
    # Không có ID dòng: giữ dòng giống nhau vì có thể là mua lặp hợp lệ.
    valid = (raw.Country.eq('United Kingdom') & raw.Quantity.gt(0)
             & raw.UnitPrice.gt(0) & ~raw.InvoiceNo.str.upper().str.startswith('C')
             & raw.StockCode.str.fullmatch(r'\d{5}[A-Za-z]?')
             & raw.InvoiceDate.notna())
    clean = raw.loc[valid].copy()
    clean['Date'] = clean.InvoiceDate.dt.normalize()
    # Ngày cuối có thể chưa đủ 24 giờ; loại để tránh nhãn không đầy đủ.
    clean = clean[clean.Date < clean.Date.max()]
    selection_end = clean.Date.min() + pd.Timedelta(days=59)
    initial = clean[clean.Date <= selection_end]
    products = initial.groupby('StockCode').Quantity.sum().nlargest(top_n).index.tolist()
    clean = clean[clean.StockCode.isin(products)].copy()
    dates = pd.date_range(clean.Date.min(), clean.Date.max(), freq='D')
    index = pd.MultiIndex.from_product([products, dates], names=['StockCode', 'Date'])
    daily = clean.groupby(['StockCode', 'Date']).agg(UnitsSold=('Quantity', 'sum'),
                                                        ObservedPrice=('UnitPrice', 'median'))
    daily = daily.reindex(index).reset_index()
    # Không giao dịch = 0 lượng bán quan sát, không suy ra nhu cầu khi hết hàng.
    daily['UnitsSold'] = daily.UnitsSold.fillna(0)
    daily = daily.sort_values(['StockCode', 'Date']).reset_index(drop=True)
    groups = daily.groupby('StockCode', sort=False)
    daily['PriceHistory'] = groups.ObservedPrice.transform(lambda x: x.shift(1).ffill())
    for lag in (1, 7):
        daily[f'Lag{lag}'] = groups.UnitsSold.shift(lag)
    for window in (7, 28):
        daily[f'Mean{window}'] = groups.UnitsSold.transform(
            lambda x: x.shift(1).rolling(window, min_periods=window).mean())
    panel = daily[daily.Date > selection_end].sort_values(['Date', 'StockCode']).reset_index(drop=True)
    descriptions = initial[initial.StockCode.isin(products)].dropna(subset=['Description'])
    catalog = descriptions.groupby('StockCode').Description.last().to_dict()
    quality.update({'valid_selected_transactions': len(clean), 'panel_rows': len(panel),
                    'selection_end': str(selection_end.date()), 'products': products,
                    'source': SOURCE, 'license': 'CC BY 4.0',
                    'sha256': hashlib.sha256(RAW.read_bytes()).hexdigest(),
                    'zero_sales_assumption': 'No recorded transaction means zero observed sales; stockouts unknown.',
                    'duplicates_policy': 'Keep: identical rows may be legitimate repeated purchase lines.'})
    (ROOT / 'data/processed').mkdir(parents=True, exist_ok=True)
    (ROOT / 'results').mkdir(exist_ok=True)
    panel.to_csv(ROOT / 'data/processed/sales.csv', index=False)
    daily.to_csv(ROOT / 'data/processed/history.csv', index=False)
    raw.describe(include='all').to_csv(ROOT / 'results/raw_describe.csv')
    (ROOT / 'results/data_quality.json').write_text(json.dumps(quality, indent=2, default=int), encoding='utf-8')
    (ROOT / 'data/processed/catalog.json').write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding='utf-8')
    return panel


if __name__ == '__main__':
    print(prepare_data().shape)
