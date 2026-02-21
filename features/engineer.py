"""
Feature engineering pipeline for the Early Warning System.

Transforms raw daily data into ML-ready features with rolling stats,
rate-of-change, cross-feature interactions, lags, anomaly flags, and
temporal encodings.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
from typing import Optional, List, Any

# Standard project root discovery
root = Path(__file__).resolve().parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import config


# ── Numeric feature columns used for engineering ──────────────────────────────
RAW_NUMERIC_COLS = [
    "cpi", "inflation_rate", "inflation_yoy",
    "fuel_price", "fuel_price_change",
    "sentiment_score", "sentiment_volatility",
    "unemployment_rate", "unemployment_change",
    "temp_anomaly", "temp_absolute", "rain_anomaly", "rain_absolute",
]


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add rolling mean, std, min, max for each numeric column."""
    for col in RAW_NUMERIC_COLS:
        if col not in df.columns:
            continue
        for w in config.ROLLING_WINDOWS:
            rolled = df.groupby("region")[col].transform(
                lambda s: s.rolling(w, min_periods=1)
            )
            # We need individual rolling stats
            grp = df.groupby("region")[col]
            df[f"{col}_rmean_{w}"] = grp.transform(
                lambda s: s.rolling(w, min_periods=1).mean()
            )
            df[f"{col}_rstd_{w}"] = grp.transform(
                lambda s: s.rolling(w, min_periods=1).std().fillna(0)
            )
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lag features for key columns."""
    key_cols = [
        "inflation_rate", "fuel_price", "sentiment_score",
        "unemployment_rate", "temp_anomaly",
    ]
    for col in key_cols:
        if col not in df.columns:
            continue
        for lag in config.LAG_PERIODS:
            df[f"{col}_lag_{lag}"] = df.groupby("region")[col].shift(lag)
    return df


def add_rate_of_change(df: pd.DataFrame) -> pd.DataFrame:
    """Add week-over-week and month-over-month rate of change."""
    key_cols = ["cpi", "fuel_price", "unemployment_rate", "sentiment_score"]
    for col in key_cols:
        if col not in df.columns:
            continue
        grp = df.groupby("region")[col]
        df[f"{col}_wow_change"] = grp.transform(lambda s: s.pct_change(7).fillna(0))
        df[f"{col}_mom_change"] = grp.transform(lambda s: s.pct_change(30).fillna(0))
    return df


def add_cross_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Add interaction features between key variables."""
    interactions = [
        ("inflation_rate", "unemployment_rate", "misery_index"),
        ("fuel_price_change", "sentiment_score", "fuel_sentiment_interact"),
        ("temp_anomaly", "sentiment_score", "weather_sentiment_interact"),
        ("inflation_rate", "fuel_price", "inflation_fuel_interact"),
        ("unemployment_rate", "sentiment_score", "unemp_sentiment_interact"),
    ]
    for col_a, col_b, name in interactions:
        if col_a in df.columns and col_b in df.columns:
            df[name] = df[col_a] * df[col_b]
    return df


def add_anomaly_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Flag Z-score anomalies (|z| > 2) for key features."""
    key_cols = [
        "inflation_rate", "fuel_price", "sentiment_score",
        "unemployment_rate", "temp_anomaly", "rain_anomaly",
    ]
    for col in key_cols:
        if col not in df.columns:
            continue
        mean = df.groupby("region")[col].transform("mean")
        std = df.groupby("region")[col].transform("std")
        z = (df[col] - mean) / (std + 1e-8)
        df[f"{col}_zscore"] = z
        df[f"{col}_anomaly"] = (z.abs() > 2).astype(int)
    return df


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add temporal encoding features."""
    dt = pd.to_datetime(df["date"])
    df["month"] = dt.dt.month
    df["day_of_week"] = dt.dt.dayofweek
    df["quarter"] = dt.dt.quarter
    df["day_of_year"] = dt.dt.dayofyear
    df["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)

    # Cyclical encoding
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    return df


def add_stress_composite(df: pd.DataFrame) -> pd.DataFrame:
    """Create a composite stress index from multiple features."""
    components = []
    weights = []

    if "inflation_rate_zscore" in df.columns:
        components.append(df["inflation_rate_zscore"].clip(-3, 3) / 3)
        weights.append(0.25)
    if "fuel_price_zscore" in df.columns:
        components.append(df["fuel_price_zscore"].clip(-3, 3) / 3)
        weights.append(0.15)
    if "sentiment_score_zscore" in df.columns:
        # Invert: low sentiment = high stress
        components.append(-df["sentiment_score_zscore"].clip(-3, 3) / 3)
        weights.append(0.25)
    if "unemployment_rate_zscore" in df.columns:
        components.append(df["unemployment_rate_zscore"].clip(-3, 3) / 3)
        weights.append(0.20)
    if "temp_anomaly_zscore" in df.columns:
        components.append(df["temp_anomaly_zscore"].abs().clip(0, 3) / 3)
        weights.append(0.15)

    if components:
        total_w = sum(weights)
        df["stress_composite"] = sum(
            w / total_w * c for w, c in zip(weights, components)
        )
    return df


# ── Main Pipeline ──────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """
    Run the full feature engineering pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Raw data with columns: date, region, + raw feature columns.
    save : bool
        Whether to save the engineered features to disk.

    Returns
    -------
    pd.DataFrame
        Engineered feature matrix.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["region", "date"]).reset_index(drop=True)

    print("  → Rolling features...")
    df = add_rolling_features(df)

    print("  → Lag features...")
    df = add_lag_features(df)

    print("  → Rate of change...")
    df = add_rate_of_change(df)

    print("  → Cross interactions...")
    df = add_cross_interactions(df)

    print("  → Anomaly flags...")
    df = add_anomaly_flags(df)

    print("  → Temporal features...")
    df = add_temporal_features(df)

    print("  → Stress composite...")
    df = add_stress_composite(df)

    # Drop rows with NaN from lag/rolling (first few rows per region)
    initial_len = len(df)
    df = df.dropna().reset_index(drop=True)
    dropped = initial_len - len(df)
    print(f"  → Dropped {dropped:,} rows with NaN (lag/rolling warmup)")

    if save:
        out_path = config.DATA_DIR / "engineered_features.csv"
        df.to_csv(out_path, index=False)
        print(f"✓ Engineered features saved to {out_path}  ({len(df):,} rows, {len(df.columns)} cols)")

    return df


if __name__ == "__main__":
    # Quick test with synthetic data
    from data.synthetic_generator import generate_all_data

    data = generate_all_data(save=False)
    full_df = data["full"]
    features_df = engineer_features(full_df)
    print(f"\nFinal shape: {features_df.shape}")
    print(f"Columns: {list(features_df.columns)}")
