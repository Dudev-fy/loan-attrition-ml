"""
Model & preprocessing pipeline builders.
"""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from .config import RANDOM_STATE


def _make_onehot():
    """
    scikit-learn changed OneHotEncoder arg name from sparse -> sparse_output.
    This helper keeps your code working on older/newer versions.
    """
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def split_feature_types(X):
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
    return numeric_features, categorical_features


def build_preprocess_for_logreg(numeric_features, categorical_features):
    num = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", _make_onehot()),
        ]
    )
    return ColumnTransformer(
        transformers=[("num", num, numeric_features), ("cat", cat, categorical_features)],
        remainder="drop",
    )


def build_preprocess_for_rf(numeric_features, categorical_features):
    num = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    cat = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", _make_onehot()),
        ]
    )
    return ColumnTransformer(
        transformers=[("num", num, numeric_features), ("cat", cat, categorical_features)],
        remainder="drop",
    )


def build_logreg_pipeline(numeric_features, categorical_features):
    preprocess = build_preprocess_for_logreg(numeric_features, categorical_features)
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    return Pipeline(steps=[("preprocess", preprocess), ("model", model)])


def build_rf_pipeline(numeric_features, categorical_features):
    preprocess = build_preprocess_for_rf(numeric_features, categorical_features)
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=50,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    return Pipeline(steps=[("preprocess", preprocess), ("model", model)])
