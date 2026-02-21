"""
Structural VAR model for multivariate time series analysis.

Fits VAR models per region, computes impulse response functions (IRFs),
runs Granger causality tests, and generates forecasts.
"""

import numpy as np
import pandas as pd
import warnings
from pathlib import Path
from statsmodels.tsa.api import VAR as StatsVAR
from statsmodels.tsa.stattools import grangercausalitytests
from scipy import stats
import sys
from typing import Dict, Any, Optional, List

# Standard project root discovery
root = Path(__file__).resolve().parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import config

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Key variables for VAR analysis
VAR_VARIABLES = [
    "inflation_rate",
    "fuel_price",
    "sentiment_score",
    "unemployment_rate",
    "temp_anomaly",
]


def prepare_var_data(df: pd.DataFrame, region: str) -> pd.DataFrame:
    """Extract and prepare time series for a single region."""
    region_df = df[df["region"] == region].copy()
    region_df = region_df.sort_values("date").reset_index(drop=True)

    # Select VAR variables that exist
    available = [c for c in VAR_VARIABLES if c in region_df.columns]
    var_df = region_df[["date"] + available].copy()
    var_df = var_df.set_index("date")

    # Resample to weekly frequency to reduce noise
    var_df = var_df.resample("W").mean().dropna()

    # Standardize for stable estimation
    var_df = (var_df - var_df.mean()) / (var_df.std() + 1e-8)

    return var_df


def fit_var_model(var_df: pd.DataFrame) -> dict:
    """
    Fit a VAR model and extract key outputs.

    Returns dict with: model, results, optimal_lag, aic, bic
    """
    try:
        model = StatsVAR(var_df)
        # Select optimal lag order
        lag_order = model.select_order(maxlags=config.VAR_MAX_LAGS)
        optimal_lag = max(getattr(lag_order, config.VAR_IC, 1), 1)

        results = model.fit(optimal_lag)

        return {
            "model": model,
            "results": results,
            "optimal_lag": optimal_lag,
            "aic": results.aic,
            "bic": results.bic,
            "summary": str(results.summary()),
        }
    except Exception as e:
        print(f"    ⚠ VAR fitting failed: {e}")
        return None


def compute_irf(var_results, periods: int = 20) -> dict:
    """
    Compute impulse response functions.

    Returns dict mapping (impulse_var, response_var) → response array.
    """
    try:
        irf = var_results.irf(periods=periods)
        irf_data = {}
        var_names = var_results.names

        for i, impulse in enumerate(var_names):
            for j, response in enumerate(var_names):
                irf_data[(impulse, response)] = irf.irfs[:, j, i]

        return {
            "irf_object": irf,
            "irf_data": irf_data,
            "var_names": var_names,
            "periods": periods,
        }
    except Exception as e:
        print(f"    ⚠ IRF computation failed: {e}")
        return None


def run_granger_tests(var_df: pd.DataFrame, max_lag: int = 4) -> pd.DataFrame:
    """
    Run Granger causality tests between all pairs of variables.

    Returns DataFrame with columns: cause, effect, lag, f_stat, p_value, significant
    """
    variables = var_df.columns.tolist()
    results = []

    for cause in variables:
        for effect in variables:
            if cause == effect:
                continue
            try:
                test_data = var_df[[effect, cause]].dropna()
                if len(test_data) < max_lag * 3:
                    continue

                gc_result = grangercausalitytests(
                    test_data, maxlag=max_lag, verbose=False
                )

                for lag in range(1, max_lag + 1):
                    if lag in gc_result:
                        f_test = gc_result[lag][0]["ssr_ftest"]
                        results.append({
                            "cause": cause,
                            "effect": effect,
                            "lag": lag,
                            "f_stat": f_test[0],
                            "p_value": f_test[1],
                            "significant": f_test[1] < 0.05,
                        })
            except Exception:
                continue

    return pd.DataFrame(results)


def generate_forecasts(var_results, steps: int = 12) -> pd.DataFrame:
    """Generate forward forecasts from the VAR model."""
    try:
        forecast = var_results.forecast(var_results.endog[-var_results.k_ar:], steps=steps)
        forecast_df = pd.DataFrame(
            forecast,
            columns=var_results.names,
            index=range(1, steps + 1),
        )
        forecast_df.index.name = "steps_ahead"
        return forecast_df
    except Exception as e:
        print(f"    ⚠ Forecast generation failed: {e}")
        return pd.DataFrame()


# ── Full Pipeline ──────────────────────────────────────────────────────────────

def run_var_pipeline(
    df: pd.DataFrame,
    save: bool = True,
) -> dict:
    """
    Run the full VAR analysis pipeline across all regions.

    Parameters
    ----------
    df : pd.DataFrame
        Engineered features DataFrame.
    save : bool
        Save results to disk.

    Returns
    -------
    dict with keys: region_results, granger_all, irf_all, forecasts_all
    """
    region_results = {}
    all_granger = []
    all_irf_data = {}
    all_forecasts = {}

    for region in config.REGIONS:
        print(f"  → VAR analysis for {region}...")

        var_df = prepare_var_data(df, region)
        if len(var_df) < 50:
            print(f"    ⚠ Insufficient data for {region}, skipping")
            continue

        # Fit VAR model
        fit_result = fit_var_model(var_df)
        if fit_result is None:
            continue

        print(f"    Optimal lag: {fit_result['optimal_lag']}, AIC: {fit_result['aic']:.2f}")

        # Impulse Response Functions
        irf_result = compute_irf(fit_result["results"])
        if irf_result:
            all_irf_data[region] = irf_result

        # Granger Causality
        granger_df = run_granger_tests(var_df, max_lag=fit_result["optimal_lag"])
        if len(granger_df) > 0:
            granger_df["region"] = region
            all_granger.append(granger_df)

        # Forecasts
        forecast_df = generate_forecasts(fit_result["results"])
        if len(forecast_df) > 0:
            all_forecasts[region] = forecast_df

        region_results[region] = fit_result

    # Combine Granger results
    granger_all = pd.concat(all_granger, ignore_index=True) if all_granger else pd.DataFrame()

    if save and len(granger_all) > 0:
        granger_all.to_csv(config.RESULTS_DIR / "granger_causality.csv", index=False)
        print(f"✓ Granger causality results saved ({len(granger_all)} tests)")

    print(f"✓ VAR pipeline completed for {len(region_results)} regions")

    return {
        "region_results": region_results,
        "granger_all": granger_all,
        "irf_all": all_irf_data,
        "forecasts_all": all_forecasts,
    }


if __name__ == "__main__":
    from data.synthetic_generator import generate_all_data
    from features.engineer import engineer_features

    data = generate_all_data(save=False)
    eng = engineer_features(data["full"], save=False)
    results = run_var_pipeline(eng, save=False)
    print(f"\nRegions analyzed: {len(results['region_results'])}")
    print(f"Granger tests: {len(results['granger_all'])}")
