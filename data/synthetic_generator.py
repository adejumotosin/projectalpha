"""
Synthetic data generator for the Early Warning System.

Generates realistic, correlated datasets across 5 feature domains
(inflation, fuel prices, sentiment, unemployment, weather) plus
ground-truth protest labels for multiple regions over a date range.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
from typing import List, Dict, Any, Optional

# Standard project root discovery
root = Path(__file__).resolve().parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import config


def _seed():
    np.random.seed(config.SEED)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _date_range(freq: str = "D") -> pd.DatetimeIndex:
    return pd.date_range(config.START_DATE, config.END_DATE, freq=freq)


def _add_trend_and_noise(base, n, trend_strength=0.001, noise_std=0.02):
    trend = np.linspace(0, trend_strength * n, n)
    noise = np.random.normal(0, noise_std, n)
    return base + trend + noise


def _inject_shocks(series: np.ndarray, n_shocks: int = 5, magnitude: float = 2.0):
    """Inject random shocks into a time series."""
    shock_indices = np.random.choice(len(series), n_shocks, replace=False)
    shocked = series.copy()
    for idx in shock_indices:
        duration = np.random.randint(5, 30)
        end = min(idx + duration, len(series))
        shock_size = np.random.uniform(0.5, magnitude) * np.random.choice([-1, 1])
        decay = np.exp(-np.linspace(0, 3, end - idx))
        shocked[idx:end] += shock_size * decay
    return shocked


# ── Feature Generators ─────────────────────────────────────────────────────────

def generate_inflation(dates: pd.DatetimeIndex, region: str) -> pd.DataFrame:
    """Generate monthly CPI-based inflation data, forward-filled to daily."""
    monthly = pd.date_range(dates[0], dates[-1], freq="MS")
    n = len(monthly)
    region_hash = hash(region) % 100
    base_cpi = 100 + region_hash * 0.3

    cpi = _add_trend_and_noise(
        np.full(n, base_cpi), n, trend_strength=0.05, noise_std=0.8
    )
    cpi = _inject_shocks(cpi, n_shocks=3, magnitude=3.0)

    monthly_df = pd.DataFrame({"date": monthly, "cpi": cpi})
    monthly_df["inflation_rate"] = monthly_df["cpi"].pct_change().fillna(0) * 100
    monthly_df["inflation_yoy"] = monthly_df["cpi"].pct_change(12).fillna(0) * 100

    # Forward-fill to daily
    daily = pd.DataFrame({"date": dates})
    merged = daily.merge(monthly_df, on="date", how="left").ffill().bfill()
    merged["region"] = region
    return merged[["date", "region", "cpi", "inflation_rate", "inflation_yoy"]]


def generate_fuel_prices(dates: pd.DatetimeIndex, region: str) -> pd.DataFrame:
    """Generate daily fuel prices with global correlation + regional noise."""
    n = len(dates)
    region_hash = hash(region) % 50
    base_price = 1.2 + region_hash * 0.02

    global_trend = np.sin(np.linspace(0, 4 * np.pi, n)) * 0.3
    prices = _add_trend_and_noise(
        np.full(n, base_price) + global_trend, n, trend_strength=0.0005, noise_std=0.05
    )
    prices = _inject_shocks(prices, n_shocks=6, magnitude=0.5)
    prices = np.maximum(prices, 0.5)  # floor

    df = pd.DataFrame({
        "date": dates,
        "region": region,
        "fuel_price": prices,
        "fuel_price_change": np.concatenate([[0], np.diff(prices)]),
    })
    return df


def generate_sentiment(dates: pd.DatetimeIndex, region: str) -> pd.DataFrame:
    """Generate daily sentiment scores with event-driven spikes."""
    n = len(dates)
    base_sentiment = 0.5 + np.random.uniform(-0.1, 0.1)

    sentiment = _add_trend_and_noise(
        np.full(n, base_sentiment), n, trend_strength=0.0001, noise_std=0.08
    )
    # Inject negative sentiment events (correlated with unrest periods)
    event_indices = np.random.choice(n, 8, replace=False)
    for idx in event_indices:
        duration = np.random.randint(3, 14)
        end = min(idx + duration, n)
        drop = np.random.uniform(0.15, 0.4)
        decay = np.exp(-np.linspace(0, 2, end - idx))
        sentiment[idx:end] -= drop * decay

    sentiment = np.clip(sentiment, 0, 1)

    df = pd.DataFrame({
        "date": dates,
        "region": region,
        "sentiment_score": sentiment,
        "sentiment_volatility": pd.Series(sentiment).rolling(7, min_periods=1).std().values,
    })
    return df


def generate_unemployment(dates: pd.DatetimeIndex, region: str) -> pd.DataFrame:
    """Generate monthly unemployment rates, forward-filled to daily."""
    monthly = pd.date_range(dates[0], dates[-1], freq="MS")
    n = len(monthly)
    region_hash = hash(region) % 30
    base_rate = 5.0 + region_hash * 0.3

    unemp = _add_trend_and_noise(
        np.full(n, base_rate), n, trend_strength=0.02, noise_std=0.3
    )
    unemp = _inject_shocks(unemp, n_shocks=2, magnitude=2.0)
    unemp = np.maximum(unemp, 1.0)

    monthly_df = pd.DataFrame({
        "date": monthly,
        "unemployment_rate": unemp,
        "unemployment_change": np.concatenate([[0], np.diff(unemp)]),
    })

    daily = pd.DataFrame({"date": dates})
    merged = daily.merge(monthly_df, on="date", how="left").ffill().bfill()
    merged["region"] = region
    return merged[["date", "region", "unemployment_rate", "unemployment_change"]]


def generate_weather(dates: pd.DatetimeIndex, region: str) -> pd.DataFrame:
    """Generate daily weather anomaly data with seasonal patterns."""
    n = len(dates)
    day_of_year = dates.dayofyear.values

    # Temperature anomaly (seasonal baseline + noise)
    seasonal_temp = 15 * np.sin(2 * np.pi * day_of_year / 365)
    temp_anomaly = np.random.normal(0, 2.5, n)
    temp_anomaly = _inject_shocks(temp_anomaly, n_shocks=4, magnitude=5.0)

    # Rainfall anomaly
    seasonal_rain = 50 + 30 * np.sin(2 * np.pi * (day_of_year + 90) / 365)
    rain_anomaly = np.random.exponential(10, n) - 10
    rain_anomaly = _inject_shocks(rain_anomaly, n_shocks=3, magnitude=30.0)

    df = pd.DataFrame({
        "date": dates,
        "region": region,
        "temp_anomaly": temp_anomaly,
        "temp_absolute": seasonal_temp + 20 + temp_anomaly,
        "rain_anomaly": rain_anomaly,
        "rain_absolute": np.maximum(seasonal_rain + rain_anomaly, 0),
    })
    return df


def generate_protest_labels(
    inflation_df: pd.DataFrame,
    fuel_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
    unemployment_df: pd.DataFrame,
    weather_df: pd.DataFrame,
) -> pd.Series:
    """
    Generate protest labels correlated with feature stress signals.
    Higher probability when: high inflation, fuel spikes, low sentiment,
    high unemployment, extreme weather.
    """
    n = len(inflation_df)

    # Compute stress score from each feature
    stress = np.zeros(n)
    stress += np.clip((inflation_df["inflation_rate"].values - 0.3) * 2, 0, 1) * 0.25
    stress += np.clip((fuel_df["fuel_price_change"].values) * 5, 0, 1) * 0.15
    stress += np.clip((1 - sentiment_df["sentiment_score"].values) * 1.5, 0, 1) * 0.25
    stress += np.clip((unemployment_df["unemployment_rate"].values - 6) / 10, 0, 1) * 0.20
    stress += np.clip(np.abs(weather_df["temp_anomaly"].values) / 10, 0, 1) * 0.15

    # Add noise and convert to probability
    prob = np.clip(stress + np.random.normal(0, 0.05, n), 0.02, 0.95)

    # Sample binary labels
    labels = np.random.binomial(1, prob)
    return pd.Series(labels, name="protest")


# ── Main Generator ─────────────────────────────────────────────────────────────

def generate_all_data(save: bool = True) -> dict:
    """
    Generate synthetic data for all regions and features.

    Returns a dict with keys: 'features' (DataFrame), 'labels' (Series).
    """
    _seed()
    dates = _date_range("D")
    all_rows = []

    for region in config.REGIONS:
        infl = generate_inflation(dates, region)
        fuel = generate_fuel_prices(dates, region)
        sent = generate_sentiment(dates, region)
        unem = generate_unemployment(dates, region)
        weat = generate_weather(dates, region)

        # Merge all features on date
        merged = infl.copy()
        for df in [fuel, sent, unem, weat]:
            cols = [c for c in df.columns if c not in ("date", "region")]
            merged = merged.merge(
                df[["date"] + cols], on="date", how="left"
            )

        # Generate correlated protest labels
        merged["protest"] = generate_protest_labels(
            infl, fuel, sent, unem, weat
        ).values

        all_rows.append(merged)

    combined = pd.concat(all_rows, ignore_index=True)

    if save:
        out_path = config.DATA_DIR / "synthetic_data.csv"
        combined.to_csv(out_path, index=False)
        print(f"✓ Synthetic data saved to {out_path}  ({len(combined):,} rows)")

    return {
        "features": combined.drop(columns=["protest"]),
        "labels": combined["protest"],
        "full": combined,
    }


if __name__ == "__main__":
    data = generate_all_data()
    print(f"  Shape: {data['full'].shape}")
    print(f"  Regions: {data['full']['region'].nunique()}")
    print(f"  Protest rate: {data['labels'].mean():.2%}")
