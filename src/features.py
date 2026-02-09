"""
Feature engineering utilities.
"""

from __future__ import annotations

import pandas as pd


def parse_emp_length(value) -> float | None:
    """
    Convert LendingClub emp_length strings to a number of years.

    Examples:
      "10+ years" -> 10
      "< 1 year"  -> 0
      "3 years"   -> 3
      NaN         -> None
    """
    if pd.isna(value):
        return None
    s = str(value).strip()
    if s == "10+ years":
        return 10
    if s == "< 1 year":
        return 0
    digits = "".join(ch for ch in s if ch.isdigit())
    return int(digits) if digits else None


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add engineered features used in modeling.

    Adds:
      - emp_length_num
      - credit_age_years (based on issue_d and earliest_cr_line)
    """
    out = df.copy()

    # Employment length -> numeric
    if "emp_length" in out.columns:
        out["emp_length_num"] = out["emp_length"].apply(parse_emp_length)

    # Credit history length in years
    if "issue_d" in out.columns and "earliest_cr_line" in out.columns:
        credit_age_days = (out["issue_d"] - out["earliest_cr_line"]).dt.days
        out["credit_age_years"] = credit_age_days / 365.25

    return out
