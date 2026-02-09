"""
Data loading and cleaning.
"""

from __future__ import annotations

import pandas as pd

from .config import GOOD_STATUSES, BAD_STATUSES, USECOLS
from .features import add_engineered_features


def load_loans_csv(path: str, usecols: list[str] | None = None) -> pd.DataFrame:
    """
    Memory-friendly CSV read: loads only selected columns by default.
    """
    if usecols is None:
        usecols = USECOLS

    df = pd.read_csv(path, usecols=usecols, low_memory=False)
    return df


def make_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only clean final outcomes and create a binary target.
    """
    out = df[df["loan_status"].isin(GOOD_STATUSES + BAD_STATUSES)].copy()
    out["target"] = out["loan_status"].map(
        {"Fully Paid": 0, "Charged Off": 1, "Default": 1}
    )
    return out


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse LendingClub month-year strings into datetime.
    """
    out = df.copy()
    out["issue_d"] = pd.to_datetime(out["issue_d"], format="%b-%Y", errors="coerce")
    out["earliest_cr_line"] = pd.to_datetime(
        out["earliest_cr_line"], format="%b-%Y", errors="coerce"
    )

    out = out.dropna(subset=["issue_d"])
    return out


def clean_percent_columns(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """
    Convert percent strings like "13.56%" to float 13.56.
    """
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = out[col].astype(str).str.replace("%", "", regex=False)
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def prepare_dataframe(path: str) -> pd.DataFrame:
    """
    End-to-end dataframe preparation (no train/test split yet).
    """
    df = load_loans_csv(path)
    df = make_target(df)
    df = parse_dates(df)
    df = clean_percent_columns(df, cols=["int_rate", "revol_util"])
    df = add_engineered_features(df)
    return df


def time_split(df: pd.DataFrame, cutoff: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Time-based split using issue_d to simulate predicting future loans.
    """
    cutoff_ts = pd.Timestamp(cutoff)
    train_df = df[df["issue_d"] < cutoff_ts].copy()
    test_df = df[df["issue_d"] >= cutoff_ts].copy()
    return train_df, test_df
