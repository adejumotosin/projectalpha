"""
Ensemble risk scoring engine.

Combines outputs from XGBoost, VAR, and causal discovery models
into a unified risk score per region and time period.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
from typing import Optional, Any, Dict

# Standard project root discovery
root = Path(__file__).resolve().parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import config

def compute_xgboost_risk(
    probabilities: np.ndarray,
    dates: pd.Series,
    regions: pd.Series,
) -> pd.DataFrame:
    """Convert XGBoost probabilities to risk component."""
    return pd.DataFrame({
        "date": dates.values,
        "region": regions.values,
        "xgb_risk": probabilities,
    })


def compute_var_risk(var_results: Optional[dict], df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert VAR forecasts and IRF magnitudes to a risk component.
    Higher forecast stress and larger IRF responses → higher risk.
    """
    if var_results is None:
        return pd.DataFrame(columns=["date", "region", "var_risk"])

    records = []

    for region, forecast_df in var_results.get("forecasts_all", {}).items():
        if forecast_df.empty:
            continue

        # Aggregate forecast stress: mean absolute forecast value
        stress = forecast_df.abs().mean().mean()
        stress_normalized = min(stress / 2.0, 1.0)  # normalize to [0,1]

        # Get IRF-based risk: how much protest-related variables respond to shocks
        irf_risk = 0.0
        irf_data = var_results.get("irf_all", {}).get(region, {})
        if irf_data and "irf_data" in irf_data:
            # Sum absolute responses of sentiment to other shocks
            for (impulse, response), values in irf_data["irf_data"].items():
                    # Explicitly cast to float to satisfy strict type checkers
                    val_mean = np.abs(values).mean()
                    mag: float = float(val_mean) if not isinstance(val_mean, str) else 0.0
                    irf_risk = float(irf_risk) + mag
            irf_risk = min(float(irf_risk), 1.0)

        combined = 0.6 * stress_normalized + 0.4 * irf_risk

        # Get region dates from original data
        region_dates = df[df["region"] == region]["date"].unique()
        for date in region_dates:
            records.append({
                "date": date,
                "region": region,
                "var_risk": combined,
            })

    return pd.DataFrame(records) if records else pd.DataFrame(
        columns=["date", "region", "var_risk"]
    )


def compute_causal_risk(causal_results: Optional[dict], df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert causal discovery outputs to a risk component.
    Higher causal stress from root causes → higher risk.
    """
    if causal_results is None:
        return pd.DataFrame(columns=["date", "region", "causal_risk"])

    records = []
    root_analysis = causal_results.get("root_cause_analysis", {})
    edges = causal_results.get("combined_result", {}).get("edges", pd.DataFrame())

    # Base causal risk from direct effects on protest
    direct_effects = root_analysis.get("direct_effects", [])
    base_causal_risk = 0.0
    if direct_effects:
        base_causal_risk = min(
            sum(e.get("abs_weight", 0) for e in direct_effects) / len(direct_effects),
            1.0,
        )

    for region in config.REGIONS:
        # Region-specific adjustment from regional causal analysis
        region_result = causal_results.get("region_results", {}).get(region, {})
        region_adj = 0.0
        if region_result:
            region_edges = region_result.get("edges", pd.DataFrame())
            if isinstance(region_edges, pd.DataFrame) and not region_edges.empty:
                protest_edges = region_edges[region_edges["effect"] == "protest"]
                if not protest_edges.empty:
                    region_adj = min(protest_edges["abs_weight"].mean(), 0.5)

        combined = min(base_causal_risk + region_adj, 1.0)

        region_dates = df[df["region"] == region]["date"].unique()
        for date in region_dates:
            records.append({
                "date": date,
                "region": region,
                "causal_risk": combined,
            })

    return pd.DataFrame(records) if records else pd.DataFrame(
        columns=["date", "region", "causal_risk"]
    )


def classify_risk(score: float) -> str:
    """Classify a risk score into a category."""
    if score < config.RISK_THRESHOLDS["LOW"]:
        return "LOW"
    elif score < config.RISK_THRESHOLDS["MODERATE"]:
        return "MODERATE"
    elif score < config.RISK_THRESHOLDS["HIGH"]:
        return "HIGH"
    else:
        return "CRITICAL"


def detect_trend(series: pd.Series, window: int = 7) -> str:
    """Detect risk trend: RISING, FALLING, or STABLE."""
    if len(series) < window * 2:
        return "STABLE"

    recent = series.tail(window).mean()
    previous = series.iloc[-2 * window : -window].mean()
    change = (recent - previous) / (previous + 1e-8)

    if change > 0.1:
        return "RISING"
    elif change < -0.1:
        return "FALLING"
    return "STABLE"


# ── Main Pipeline ──────────────────────────────────────────────────────────────

def compute_risk_scores(
    df: pd.DataFrame,
    xgb_results: Optional[dict] = None,
    var_results: Optional[dict] = None,
    causal_results: Optional[dict] = None,
    save: bool = True,
) -> pd.DataFrame:
    """
    Compute unified risk scores from all model outputs.

    Parameters
    ----------
    df : pd.DataFrame
        Engineered features DataFrame with date and region.
    xgb_results : dict
        Output from XGBoost pipeline.
    var_results : dict
        Output from VAR pipeline.
    causal_results : dict
        Output from causal discovery pipeline.
    save : bool
        Save results to disk.

    Returns
    -------
    pd.DataFrame
        Risk scores per region per date.
    """
    base = df[["date", "region"]].copy()
    base["date"] = pd.to_datetime(base["date"])

    if "protest" in df.columns:
        base["actual_protest"] = df["protest"].values

    # ── XGBoost component ─────────────────────────────────────────────
    if xgb_results and "probabilities" in xgb_results:
        # XGBoost only produces test-set predictions
        test_dates = xgb_results["dates_test"]
        xgb_probs = xgb_results["probabilities"]

        # Map back to the full dataframe
        test_idx = test_dates.index
        base["xgb_risk"] = np.nan
        base.loc[test_idx, "xgb_risk"] = xgb_probs

        # Fill non-test rows with a neutral estimate
        base["xgb_risk"] = base["xgb_risk"].fillna(
            base.groupby("region")["xgb_risk"].transform("mean")
        ).fillna(0.5)
    else:
        base["xgb_risk"] = 0.5

    # ── VAR component ─────────────────────────────────────────────────
    if var_results:
        var_risk_df = compute_var_risk(var_results, df)
        if not var_risk_df.empty:
            var_risk_df["date"] = pd.to_datetime(var_risk_df["date"])
            base = base.merge(var_risk_df, on=["date", "region"], how="left")
        base["var_risk"] = base.get("var_risk", pd.Series(0.5)).fillna(0.5)
    else:
        base["var_risk"] = 0.5

    # ── Causal component ──────────────────────────────────────────────
    if causal_results:
        causal_risk_df = compute_causal_risk(causal_results, df)
        if not causal_risk_df.empty:
            causal_risk_df["date"] = pd.to_datetime(causal_risk_df["date"])
            base = base.merge(causal_risk_df, on=["date", "region"], how="left")
        base["causal_risk"] = base.get("causal_risk", pd.Series(0.5)).fillna(0.5)
    else:
        base["causal_risk"] = 0.5

    # ── Ensemble ──────────────────────────────────────────────────────
    w = config.ENSEMBLE_WEIGHTS
    base["risk_score"] = (
        w["xgboost"] * base["xgb_risk"] +
        w["var"] * base["var_risk"] +
        w["causal"] * base["causal_risk"]
    )
    base["risk_score"] = base["risk_score"].clip(0, 1)

    # Classify and detect trends
    base["risk_level"] = base["risk_score"].apply(classify_risk)

    # Trend per region
    trends = {}
    for region in base["region"].unique():
        region_data = base[base["region"] == region].sort_values("date")
        trends[region] = detect_trend(region_data["risk_score"])

    base["risk_trend"] = base["region"].map(trends)

    if save:
        out_path = config.RESULTS_DIR / "risk_scores.csv"
        base.to_csv(out_path, index=False)
        print(f"✓ Risk scores saved to {out_path}  ({len(base):,} rows)")

        # Summary by region
        summary = (
            base.groupby("region")
            .agg(
                mean_risk=("risk_score", "mean"),
                max_risk=("risk_score", "max"),
                critical_days=("risk_level", lambda x: int(len(x[x == "CRITICAL"]))),
                high_days=("risk_level", lambda x: int(len(x[x == "HIGH"]))),
                trend=("risk_trend", "first"),
            )
            .sort_values("mean_risk", ascending=False)
        )
        summary.to_csv(config.RESULTS_DIR / "risk_summary.csv")
        print(f"✓ Risk summary saved")
        print(summary.to_string())

    return base


if __name__ == "__main__":
    from data.synthetic_generator import generate_all_data
    from features.engineer import engineer_features

    data = generate_all_data(save=False)
    eng = engineer_features(data["full"], save=False)
    risk = compute_risk_scores(eng, save=False)
    print(f"\nRisk scores shape: {risk.shape}")
    print(risk.groupby("risk_level").size())
