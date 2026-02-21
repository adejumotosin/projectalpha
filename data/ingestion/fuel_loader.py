"""
Data loader for Fuel Prices using Yahoo Finance.
"""

import yfinance as yf
import pandas as pd
from pathlib import Path
import sys
from typing import Optional

# Standard project root discovery
root = Path(__file__).resolve().parent.parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import config


# Global proxies if regional ones aren't available
FUEL_TICKERS = {
    "Global": "BZ=F",  # Brent Crude
    "USA": "CL=F",    # WTI Crude
}


def fetch_fuel_prices(
    ticker: str = "BZ=F",
    start_date: str = config.START_DATE,
    end_date: str = config.END_DATE,
    save: bool = True,
) -> pd.DataFrame:
    """Fetch fuel price data from Yahoo Finance."""
    print(f"  → Fetching Fuel Prices for {ticker}...")
    
    try:
        data = yf.download(ticker, start=start_date, end=end_date, progress=False)
        if data.empty:
            print(f"  ⚠ No fuel price data found for {ticker}.")
            return pd.DataFrame()

        # Handle potential MultiIndex columns from newer yfinance versions
        if isinstance(data.columns, pd.MultiIndex):
            # Try to get 'Close' level if it exists, otherwise just take first col
            try:
                df = data.xs('Close', axis=1, level=0).copy()
                if isinstance(df, pd.Series):
                    df = df.to_frame(name="Close")
            except:
                df = data.iloc[:, [0]].copy()
                df.columns = ["Close"]
        else:
            df = data[["Close"]].copy()

        df.rename(columns={"Close": "fuel_price"}, inplace=True)
        df.index.name = "date"
        df = df.reset_index()

        if save:
            out_dir = config.DATA_DIR / "ingested" / "fuel"
            out_dir.mkdir(parents=True, exist_ok=True)
            df.to_csv(out_dir / "fuel_prices.csv", index=False)
            print(f"    ✓ Saved fuel prices.")

        return df

    except Exception as e:
        print(f"  ⚠ Fuel Price Fetch failed: {e}")
        return pd.DataFrame()
