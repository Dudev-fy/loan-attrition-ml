"""
Train & evaluate models for LendingClub default risk.

Run examples:
  python -m src.train --model logreg --data_path data/raw/accepted_2007_to_2018Q4.csv
  python -m src.train --model rf --threshold 0.30 --cutoff 2017-01-01

Optional:
  python -m src.train --model logreg --save_path models/logreg.joblib
"""

from __future__ import annotations

import argparse
import os
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)

from .config import DEFAULT_CUTOFF_DATE, DEFAULT_THRESHOLD, THRESHOLDS_TO_TRY
from .data import prepare_dataframe, time_split
from .modeling import build_logreg_pipeline, build_rf_pipeline, split_feature_types


DROP_COLS = ["loan_status", "emp_length", "earliest_cr_line"]


def make_xy(df: pd.DataFrame):
    X = df.drop(columns=DROP_COLS + ["target"], errors="ignore")
    y = df["target"].astype(int)
    return X, y


def eval_at_threshold(y_true, proba, threshold: float):
    pred = (proba >= threshold).astype(int)
    roc = roc_auc_score(y_true, proba)
    cm = confusion_matrix(y_true, pred)
    report = classification_report(y_true, pred, digits=4)
    return roc, cm, report


def tune_thresholds(y_true, proba, thresholds: Iterable[float]):
    rows = []
    for t in thresholds:
        pred = (proba >= t).astype(int)
        rows.append(
            {
                "threshold": float(t),
                "precision": float(precision_score(y_true, pred, zero_division=0)),
                "recall": float(recall_score(y_true, pred)),
                "f1": float(f1_score(y_true, pred)),
            }
        )
    return pd.DataFrame(rows).sort_values("threshold")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True, help="Path to accepted_2007_to_2018Q4.csv")
    parser.add_argument("--model", type=str, choices=["logreg", "rf"], default="logreg")
    parser.add_argument("--cutoff", type=str, default=DEFAULT_CUTOFF_DATE, help="Time split cutoff (YYYY-MM-DD)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Decision threshold for classification")
    parser.add_argument("--save_path", type=str, default="", help="Optional path to save trained model (joblib)")
    args = parser.parse_args()

    if not os.path.exists(args.data_path):
        raise FileNotFoundError(f"Dataset not found at: {args.data_path}")

    print(f"Loading + preparing data from: {args.data_path}")
    df = prepare_dataframe(args.data_path)
    print(f"After cleaning: {df.shape[0]:,} rows, {df.shape[1]} cols")
    print("Target distribution:\n", df["target"].value_counts(normalize=True).rename("share"))

    train_df, test_df = time_split(df, cutoff=args.cutoff)
    print(f"Train: {train_df.shape[0]:,} | Test: {test_df.shape[0]:,}")

    X_train, y_train = make_xy(train_df)
    X_test, y_test = make_xy(test_df)

    numeric_features, categorical_features = split_feature_types(X_train)
    print(f"Numeric features: {len(numeric_features)} | Categorical features: {len(categorical_features)}")

    if args.model == "logreg":
        clf = build_logreg_pipeline(numeric_features, categorical_features)
        model_name = "Logistic Regression"
    else:
        clf = build_rf_pipeline(numeric_features, categorical_features)
        model_name = "Random Forest"

    print(f"\nTraining {model_name}...")
    clf.fit(X_train, y_train)

    print("\nScoring...")
    proba = clf.predict_proba(X_test)[:, 1]

    roc, cm, report = eval_at_threshold(y_test, proba, threshold=args.threshold)
    print(f"\n{model_name} ROC-AUC: {roc:.4f}")
    print(f"Threshold: {args.threshold:.2f}")
    print("Confusion matrix:\n", cm)
    print("\nClassification report:\n", report)

    print("\nThreshold tuning (same probabilities):")
    print(tune_thresholds(y_test, proba, THRESHOLDS_TO_TRY).to_string(index=False))

    if args.save_path:
        os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
        joblib.dump(clf, args.save_path)
        print(f"\nSaved model to: {args.save_path}")


if __name__ == "__main__":
    main()
