from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import SelectPercentile, mutual_info_classif
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from src.features import add_features

def build_preprocessor(X, select_percentile=100):
    engineered = add_features(X)
    numeric = engineered.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in engineered.columns if c not in numeric]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    prep = ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical)
    ])
    # Feature selection is fitted inside each CV training fold.
    selector = SelectPercentile(score_func=mutual_info_classif,
                                percentile=select_percentile)
    return prep, selector

class FeatureEngineeringTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible wrapper for deterministic feature engineering."""
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return add_features(X)
    def get_params(self, deep=True):
        return {}
    def set_params(self, **params):
        return self

def make_pipeline(X, estimator, select_percentile=80):
    from sklearn.pipeline import Pipeline
    prep, selector = build_preprocessor(X, select_percentile)
    return Pipeline([
        ("feature_engineering", FeatureEngineeringTransformer()),
        ("preprocess", prep),
        ("select", selector),
        ("model", estimator)
    ])
