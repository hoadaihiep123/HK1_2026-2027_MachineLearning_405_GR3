from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/Online Retail.xlsx'
FEATURES = ['StockCode', 'Date', 'PriceHistory', 'Lag1', 'Lag7', 'Mean7', 'Mean28']
NUMERIC = ['PriceHistory', 'Lag1', 'Lag7', 'Mean7', 'Mean28', 'Month', 'Quarter', 'DayOfWeek', 'DayOfYear']
SOURCE = 'https://archive.ics.uci.edu/dataset/352/online-retail'
DOWNLOAD = 'https://archive.ics.uci.edu/static/public/352/online+retail.zip'
