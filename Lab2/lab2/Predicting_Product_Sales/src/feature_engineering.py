import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CalendarFeatures(TransformerMixin, BaseEstimator):
    """Biến đổi lịch thuần túy: không học từ y hay từ tương lai."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        result = X.copy()
        dates = pd.to_datetime(result['Date'])
        result['Month'] = dates.dt.month
        result['Quarter'] = dates.dt.quarter
        result['DayOfWeek'] = dates.dt.day_of_week
        result['DayOfYear'] = dates.dt.day_of_year
        return result
