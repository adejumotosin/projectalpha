"""
Data loader for World Bank Open Data.
Fetches macroeconomic indicators like Inflation and Unemployment.
"""

import pandas as pd
import wbgapi as wb
from pathlib import Path
import sys
from typing import Optional, Dict

# Standard project root discovery
root = Path(__file__).resolve().parent.parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import config


INDICATORS = {
    "NY.GDP.MKTP.CD": "gdp",
    "FP.CPI.TOTL.ZG": "inflation_rate",
    "SL.UEM.TOTL.ZS": "unemployment_rate",
}


def fetch_macro_data(
    country_iso: str,
    start_year: int = 2020,
    end_year: int = 2025,
    save: bool = True,
) -> pd.DataFrame:
    """Fetch macroeconomic data using wbgapi."""
    print(f"  → Fetching World Bank data for {country_iso}...")
    
    try:
        # Fetch data
        df = wb.data.DataFrame(
            list(INDICATORS.keys()),
            country_iso,
            time=range(start_year, end_year + 1),
            numericTimeKeys=True,
        ).transpose()

        # Rename columns
        df.columns = [INDICATORS[c] for c in df.columns]
        df.index.name = "year"
        df = df.reset_index()
        df["iso"] = country_iso

        if save:
            out_dir = config.DATA_DIR / "ingested" / "macro"
            out_dir.mkdir(parents=True, exist_ok=True)
            df.to_csv(out_dir / f"{country_iso.lower()}_macro.csv", index=False)
            print(f"    ✓ Saved World Bank data.")

        return df

    except Exception as e:
        print(f"  ⚠ World Bank Fetch failed: {e}")
        return pd.DataFrame()


def interpolate_to_daily(df: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Interpolate yearly/monthly data to daily frequency."""
    if df.empty:
        return pd.DataFrame({"date": dates})
    
    # Create a daily backbone
    daily = pd.DataFrame({"date": dates})
    daily["year"] = daily["date"].dt.year
    
    # Merge yearly data
    merged = daily.merge(df, on="year", how="left")
    
    # Interpolate numeric columns
    cols = [c for c in df.columns if c not in ("year", "iso")]
    for col in cols:
        merged[col] = merged[col].interpolate(method="linear").ffill().bfill()
        
    return merged.drop(columns=["year"])
