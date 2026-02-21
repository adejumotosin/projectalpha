"""
Temporal Aligner for real-world datasets.
Synchronizes data with different frequencies and alignments.
"""

import pandas as pd
import numpy as np
import sys
from pathlib import Path
from typing import Optional

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))
import config


def align_datasets(
    region_name: str,
    country_name: str,
    iso_code: str,
    acled_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    fuel_df: pd.DataFrame,
    date_range: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Align all datasets into a single daily DataFrame for a region.
    """
    # 1. Initialize Daily Master
    master = pd.DataFrame({"date": date_range})
    master["region"] = region_name
    master["country"] = country_name

    # 2. Align ACLED (Protests)
    if not acled_df.empty:
        acled_df["date"] = pd.to_datetime(acled_df["date"])
        # Aggregate to daily
        daily_acled = acled_df.groupby("date").size().reset_index(name="protest")
        master = master.merge(daily_acled, on="date", how="left")
        master["protest"] = master["protest"].fillna(0).astype(int)
    else:
        master["protest"] = 0

    # 3. Align Macro (Inflation/Unemployment)
    from data.ingestion.macro_loader import interpolate_to_daily
    macro_daily = interpolate_to_daily(macro_df, date_range)
    master = master.merge(macro_daily, on="date", how="left")

    # 4. Align Fuel
    if not fuel_df.empty and "fuel_price" in fuel_df.columns:
        fuel_df["date"] = pd.to_datetime(fuel_df["date"])
        master = master.merge(fuel_df[["date", "fuel_price"]], on="date", how="left")
    
    if "fuel_price" not in master.columns:
        master["fuel_price"] = 0.5
    else:
        master["fuel_price"] = master["fuel_price"].ffill().bfill().fillna(0.5)

    # 5. placeholders/warmup for missing parts
    if "sentiment_score" not in master.columns:
        master["sentiment_score"] = 0.5
    if "temp_anomaly" not in master.columns:
        master["temp_anomaly"] = 0.0

    return master
