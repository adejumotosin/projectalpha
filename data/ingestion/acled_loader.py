"""
Data loader for ACLED (Armed Conflict Location & Event Data Project).
Fetches protest and riot event data for specific countries.
"""

import pandas as pd
import numpy as np
import requests
import json
from datetime import datetime, timedelta
from pathlib import Path
import sys
from typing import Optional, Dict, Any

# Standard project root discovery
root = Path(__file__).resolve().parent.parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import config


def _get_oauth_token() -> Optional[str]:
    """Fetch access token using user credentials."""
    if not config.ACLED_EMAIL or not config.ACLED_PASSWORD:
        return None
    
    url = "https://acleddata.com/oauth/token"
    data = {
        "username": config.ACLED_EMAIL,
        "password": config.ACLED_PASSWORD,
        "grant_type": "password",
        "client_id": "acled"
    }
    
    try:
        response = requests.post(url, data=data, timeout=10)
        response.raise_for_status()
        token_data = response.json()
        return token_data.get("access_token")
    except Exception as e:
        print(f"  ⚠ ACLED OAuth login failed: {e}")
        return None


def fetch_acled_data(
    country: str,
    start_date: str = config.START_DATE,
    end_date: str = config.END_DATE,
    save: bool = True,
) -> pd.DataFrame:
    """
    Fetch protest events from ACLED API.
    Supports either ACLED_KEY or Email/Password credentials.
    """
    if not config.ACLED_EMAIL:
        print("  ⚠ ACLED_EMAIL missing. Returning empty DataFrame.")
        return pd.DataFrame()

    headers = {}
    params = {
        "country": country,
        "event_date": f"{start_date}|{end_date}",
        "event_date_where": "BETWEEN",
        "event_type": "Protests|Riots",
    }

    # Use static key if available, otherwise fallback to OAuth
    if config.ACLED_KEY:
        params["key"] = config.ACLED_KEY
        params["email"] = config.ACLED_EMAIL
        base_url = "https://api.acleddata.com/acled/read"
    else:
        token = _get_oauth_token()
        if not token:
            print("  ⚠ No ACLED_KEY found and OAuth login failed. Returning empty DataFrame.")
            return pd.DataFrame()
        headers["Authorization"] = f"Bearer {token}"
        base_url = "https://acleddata.com/api/acled/read"

    print(f"  → Fetching ACLED data for {country}...")
    try:
        response = requests.get(base_url, params=params, headers=headers)
        response.raise_for_status()
        data = response.json()

        if data.get("status") != 200:
            print(f"  ⚠ ACLED API Error: {data.get('error', 'Unknown')}")
            return pd.DataFrame()

        df = pd.DataFrame(data.get("data", []))
        if df.empty:
            print(f"  ⚠ No ACLED events found for {country}.")
            return df

        # Basic cleaning
        df["date"] = pd.to_datetime(df["event_date"])
        df = df[["date", "country", "event_type", "sub_event_type", "fatalities", "notes"]]
        
        if save:
            out_dir = config.DATA_DIR / "ingested" / "acled"
            out_dir.mkdir(parents=True, exist_ok=True)
            df.to_csv(out_dir / f"{country.lower()}_acled.csv", index=False)
            print(f"    ✓ Saved {len(df)} ACLED events.")

        return df

    except Exception as e:
        print(f"  ⚠ ACLED Fetch failed: {e}")
        return pd.DataFrame()


def aggregate_acled_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate event counts to daily level."""
    if df.empty:
        return pd.DataFrame(columns=["date", "protest_count", "fatality_count"])
    
    daily = df.groupby("date").agg(
        protest_count=("event_type", "count"),
        fatality_count=("fatalities", lambda x: pd.to_numeric(x, errors='coerce').sum())
    ).reset_index()
    
    return daily
