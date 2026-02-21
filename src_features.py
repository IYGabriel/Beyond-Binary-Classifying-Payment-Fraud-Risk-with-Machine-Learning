"""
features.py — Feature Engineering for Payment Fraud Risk Classification
Author: Iyanuoluwa Gabriel Olaniran | NCI MSc FinTech | H9PFDS
"""

import pandas as pd
import numpy as np
from typing import Tuple


# ─────────────────────────────────────────────────────────────
def load_and_merge_datasets(data_dir: str) -> pd.DataFrame:
    """
    Load all raw CSVs from data.gov.ie and merge into a
    unified analysis-ready DataFrame.

    Args:
        data_dir: Path to the directory containing raw CSV files.

    Returns:
        Merged DataFrame with standardised column names.
    """
    import glob, os
    files = glob.glob(os.path.join(data_dir, "*.csv"))
    dfs = []
    for f in files:
        df = pd.read_csv(f)
        df["source_file"] = os.path.basename(f)
        dfs.append(df)
    combined = pd.concat(dfs, ignore_index=True)
    # Standardise key column names (adjust to actual column names)
    combined.columns = [c.strip().lower().replace(" ", "_") for c in combined.columns]
    return combined


# ─────────────────────────────────────────────────────────────
def parse_reporting_period(df: pd.DataFrame,
                            period_col: str = "period") -> pd.DataFrame:
    """
    Parse reporting period strings to datetime and extract
    temporal features (year, quarter, period index).

    Args:
        df: Input DataFrame.
        period_col: Name of the period column.

    Returns:
        DataFrame with added temporal features.
    """
    df = df.copy()
    df["period_dt"] = pd.to_datetime(df[period_col], errors="coerce")
    df["year"]      = df["period_dt"].dt.year
    df["quarter"]   = df["period_dt"].dt.quarter
    df["period_idx"] = (df["year"] - df["year"].min()) * 4 + df["quarter"]
    return df


# ─────────────────────────────────────────────────────────────
def impute_missing_values(df: pd.DataFrame,
                           num_cols: list) -> pd.DataFrame:
    """
    Apply median imputation to numerical columns.
    Median is preferred over mean for skewed fraud value distributions.

    Args:
        df: Input DataFrame.
        num_cols: List of numerical column names to impute.

    Returns:
        DataFrame with imputed values.
    """
    df = df.copy()
    for col in num_cols:
        if col in df.columns:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
    return df


# ─────────────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame,
                       value_col: str  = "fraud_value_eur",
                       volume_col: str = "fraud_volume",
                       channel_col: str = "payment_type") -> pd.DataFrame:
    """
    Construct fraud-intensity features capturing scale and dynamics.

    Engineered features:
        avg_fraud_per_tx    — per-transaction fraud intensity
        value_growth_rate   — period-over-period value velocity
        volume_growth_rate  — period-over-period volume velocity
        channel_risk_ratio  — share of total fraud for each channel
        + One-hot encoded payment type dummies

    Args:
        df: Input DataFrame (post-parsing and imputation).
        value_col: Column name for fraud monetary value.
        volume_col: Column name for fraud transaction count.
        channel_col: Column name for payment channel / type.

    Returns:
        DataFrame with engineered features appended.
    """
    df = df.copy()

    # ── Scale features ──────────────────────────────────────
    df["avg_fraud_per_tx"] = df[value_col] / (df[volume_col] + 1e-9)

    # ── Temporal / velocity features ────────────────────────
    df = df.sort_values([channel_col, "period_idx"])
    df["value_growth_rate"] = (
        df.groupby(channel_col)[value_col]
          .pct_change()
          .fillna(0)
    )
    df["volume_growth_rate"] = (
        df.groupby(channel_col)[volume_col]
          .pct_change()
          .fillna(0)
    )

    # ── Concentration features ───────────────────────────────
    period_totals = df.groupby("period_idx")[value_col].transform("sum")
    df["channel_risk_ratio"] = df[value_col] / (period_totals + 1e-9)

    # ── One-hot encoding ────────────────────────────────────
    df = pd.get_dummies(df, columns=[channel_col], prefix="type", drop_first=False)

    return df


# ─────────────────────────────────────────────────────────────
def create_risk_labels(df: pd.DataFrame,
                        value_col: str  = "fraud_value_eur",
                        volume_col: str = "fraud_volume",
                        alpha: float = 0.6,
                        beta: float  = 0.4) -> pd.Series:
    """
    Construct fraud risk intensity labels via quantile-based thresholding
    on a composite Fraud Intensity Score (FIS).

    FIS_i = alpha * norm(FraudValue_i) + beta * norm(FraudVolume_i)

    Risk tiers:
        LOW    →  FIS < Q33
        MEDIUM →  Q33 ≤ FIS < Q67
        HIGH   →  FIS ≥ Q67

    Args:
        df: Feature DataFrame.
        value_col: Fraud monetary value column.
        volume_col: Fraud transaction count column.
        alpha: Weight for normalised value component.
        beta: Weight for normalised volume component.

    Returns:
        Categorical Series with labels ['LOW', 'MEDIUM', 'HIGH'].
    """
    def minmax_norm(s: pd.Series) -> pd.Series:
        rng = s.max() - s.min()
        return (s - s.min()) / (rng + 1e-9)

    v_norm = minmax_norm(df[value_col])
    n_norm = minmax_norm(df[volume_col])
    fis    = alpha * v_norm + beta * n_norm

    q33, q67 = fis.quantile([0.333, 0.667])
    labels = pd.cut(
        fis,
        bins=[-np.inf, q33, q67, np.inf],
        labels=["LOW", "MEDIUM", "HIGH"]
    )
    return labels
