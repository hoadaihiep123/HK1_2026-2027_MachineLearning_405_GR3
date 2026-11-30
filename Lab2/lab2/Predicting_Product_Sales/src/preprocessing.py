import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.config import NUMERIC


class QuantileClipper(TransformerMixin, BaseEstimator):
    """Ngưỡng outlier chỉ fit trên fold train; không cắt nhãn y."""
    def fit(self, X, y=None):
        self.lower_ = np.nanquantile(X, .01, axis=0)
        self.upper_ = np.nanquantile(X, .99, axis=0)
        return self

    def transform(self, X):
        return np.clip(X, self.lower_, self.upper_)


def make_preprocessor():
    numeric = Pipeline([('impute', SimpleImputer(strategy='median')),
                        ('clip', QuantileClipper()), ('scale', StandardScaler())])
    category = Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                         ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
    return ColumnTransformer([('numeric', numeric, NUMERIC), ('product', category, ['StockCode'])])
