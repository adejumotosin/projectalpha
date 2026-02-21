"""
Causal discovery module using LiNGAM.

Discovers causal DAG structures from observational data,
estimates causal effect magnitudes, and identifies root causes
and transmission channels for civil unrest risk factors.
"""

import numpy as np
import pandas as pd
import warnings
from pathlib import Path
import sys
from typing import Optional

# Standard project root discovery
root = Path(__file__).resolve().parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import config

warnings.filterwarnings("ignore")

# Variables for causal analysis
CAUSAL_VARIABLES = [
    "inflation_rate",
    "fuel_price",
    "sentiment_score",
    "unemployment_rate",
    "temp_anomaly",
    "protest",
]

def prepare_causal_data(df: pd.DataFrame, region: Optional[str] = None) -> pd.DataFrame:
    """
    Prepare data for causal discovery.
    Optionally filter by region; otherwise use all data.
    """
    if region:
        data = df[df["region"] == region].copy()
    else:
        data = df.copy()

    available = [c for c in CAUSAL_VARIABLES if c in data.columns]
    causal_df = data[available].copy()

    # Standardize
    causal_df = (causal_df - causal_df.mean()) / (causal_df.std() + 1e-8)

    # Remove any remaining NaN/inf
    causal_df = causal_df.replace([np.inf, -np.inf], np.nan).dropna()

    # Subsample if too large (LiNGAM is O(n²))
    if len(causal_df) > 5000:
        causal_df = causal_df.sample(5000, random_state=config.SEED)

    return causal_df


def run_lingam(causal_df: pd.DataFrame) -> dict:
    """
    Run LiNGAM causal discovery algorithm.

    Returns dict with: adjacency_matrix, causal_order, effect_strengths
    """
    try:
        import lingam

        model = lingam.DirectLiNGAM(random_state=config.SEED)
        model.fit(causal_df.values)

        variables = causal_df.columns.tolist()
        adj_matrix = pd.DataFrame(
            model.adjacency_matrix_,
            index=variables,
            columns=variables,
        )

        # Extract causal order
        causal_order = [variables[i] for i in model.causal_order_]

        # Extract significant edges (|weight| > threshold)
        threshold = 0.05
        edges = []
        for i, cause in enumerate(variables):
            for j, effect in enumerate(variables):
                weight = model.adjacency_matrix_[j, i]
                if abs(weight) > threshold and i != j:
                    edges.append({
                        "cause": cause,
                        "effect": effect,
                        "weight": weight,
                        "abs_weight": abs(weight),
                    })

        edges_df = pd.DataFrame(edges).sort_values("abs_weight", ascending=False)

        return {
            "adjacency_matrix": adj_matrix,
            "causal_order": causal_order,
            "edges": edges_df,
            "model": model,
        }

    except ImportError:
        print("    ⚠ lingam not installed, using correlation-based fallback")
        return _fallback_causal_discovery(causal_df)
    except Exception as e:
        print(f"    ⚠ LiNGAM failed ({e}), using fallback")
        return _fallback_causal_discovery(causal_df)


def _fallback_causal_discovery(causal_df: pd.DataFrame) -> dict:
    """
    Fallback causal discovery using partial correlations.
    Less principled but always works.
    """
    variables = causal_df.columns.tolist()
    corr = causal_df.corr()

    # Use absolute correlation as proxy for causal strength
    edges = []
    for i, cause in enumerate(variables):
        for j, effect in enumerate(variables):
            if i >= j:
                continue
            weight = corr.loc[cause, effect]
            if abs(weight) > 0.1:
                edges.append({
                    "cause": cause,
                    "effect": effect,
                    "weight": weight,
                    "abs_weight": abs(weight),
                })

    edges_df = pd.DataFrame(edges).sort_values("abs_weight", ascending=False)

    # Create pseudo-adjacency matrix from correlations
    adj_matrix = corr.copy()
    np.fill_diagonal(adj_matrix.values, 0)

    # Heuristic causal order: variables that correlate most with protest first
    if "protest" in variables:
        protest_corr = corr["protest"].abs().drop("protest")
        causal_order = protest_corr.sort_values(ascending=False).index.tolist()
        causal_order.append("protest")
    else:
        causal_order = variables

    return {
        "adjacency_matrix": adj_matrix,
        "causal_order": causal_order,
        "edges": edges_df,
        "model": None,
    }


def identify_root_causes(edges_df: pd.DataFrame) -> dict:
    """
    Identify root causes and transmission channels from the causal graph.

    Returns dict with root_causes, transmission_channels, direct_effects_on_protest.
    """
    if edges_df.empty:
        return {"root_causes": [], "transmission_channels": [], "direct_effects": []}

    # Variables that cause protest directly
    direct = edges_df[edges_df["effect"] == "protest"].sort_values(
        "abs_weight", ascending=False
    )

    # Variables that appear mainly as causes (not effects)
    cause_counts = edges_df["cause"].value_counts()
    effect_counts = edges_df["effect"].value_counts()

    all_vars = set(edges_df["cause"].tolist() + edges_df["effect"].tolist())
    root_scores = {}
    for v in all_vars:
        if v == "protest":
            continue
        c = cause_counts.get(v, 0)
        e = effect_counts.get(v, 0)
        root_scores[v] = c - e  # net causality score

    root_causes = sorted(root_scores.items(), key=lambda x: -x[1])

    # Transmission channels: variable A → variable B → protest
    channels = []
    if not direct.empty:
        direct_causes = set(direct["cause"].tolist())
        indirect = edges_df[
            (edges_df["effect"].isin(direct_causes)) &
            (edges_df["cause"] != "protest")
        ]
        for _, row in indirect.iterrows():
            for _, d_row in direct[direct["cause"] == row["effect"]].iterrows():
                channels.append({
                    "path": f"{row['cause']} → {row['effect']} → protest",
                    "strength": row["abs_weight"] * d_row["abs_weight"],
                })

    return {
        "root_causes": root_causes,
        "transmission_channels": sorted(channels, key=lambda x: -x["strength"]),
        "direct_effects": direct.to_dict("records") if not direct.empty else [],
    }


# ── Full Pipeline ──────────────────────────────────────────────────────────────

def run_causal_pipeline(
    df: pd.DataFrame,
    save: bool = True,
) -> dict:
    """
    Run causal discovery pipeline across all regions and combined data.

    Parameters
    ----------
    df : pd.DataFrame
        Engineered features with 'protest' column.
    save : bool
        Save results to disk.

    Returns
    -------
    dict with: combined_result, region_results, root_cause_analysis
    """
    print("  → Running causal discovery on combined data...")
    combined_data = prepare_causal_data(df)
    combined_result = run_lingam(combined_data)

    root_analysis = identify_root_causes(combined_result["edges"])

    print(f"    Causal order: {' → '.join(combined_result['causal_order'])}")
    print(f"    Edges found: {len(combined_result['edges'])}")
    if root_analysis["root_causes"]:
        top_causes = [f"{v} ({s:.2f})" for v, s in root_analysis["root_causes"][:3]]
        print(f"    Top root causes: {', '.join(top_causes)}")

    # Per-region analysis
    region_results = {}
    for region in config.REGIONS:
        try:
            region_data = prepare_causal_data(df, region)
            if len(region_data) < 100:
                continue
            result = run_lingam(region_data)
            region_results[region] = result
        except Exception as e:
            print(f"    ⚠ Causal discovery failed for {region}: {e}")

    if save:
        combined_result["edges"].to_csv(
            config.RESULTS_DIR / "causal_edges.csv", index=False
        )
        combined_result["adjacency_matrix"].to_csv(
            config.RESULTS_DIR / "causal_adjacency.csv"
        )
        print(f"✓ Causal discovery results saved")

    return {
        "combined_result": combined_result,
        "region_results": region_results,
        "root_cause_analysis": root_analysis,
    }


if __name__ == "__main__":
    from data.synthetic_generator import generate_all_data
    from features.engineer import engineer_features

    data = generate_all_data(save=False)
    eng = engineer_features(data["full"], save=False)
    results = run_causal_pipeline(eng, save=False)
    print(f"\nRegions with causal graphs: {len(results['region_results'])}")
