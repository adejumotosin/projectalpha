import sys
import argparse
import time
from pathlib import Path
import pandas as pd
from typing import Optional, Dict, Any

# Standard project root discovery
root = Path(__file__).resolve().parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import config

# Rest of the imports using module namespaces
import data.synthetic_generator as synthetic_generator
import features.engineer as engineer
import models.sentiment as sentiment
import models.xgboost_model as xgboost_model
import models.var_model as var_model
import models.causal_discovery as causal_discovery
import engine.risk_scorer as risk_scorer

import data.ingestion.acled_loader as acled_loader
import data.ingestion.macro_loader as macro_loader
import data.ingestion.fuel_loader as fuel_loader
import data.balancer as balancer


def run_real_pipeline():
    """Fetch and align real-world data for all configured regions."""
    # 1. Fetch Shared Data
    fuel_df = fuel_loader.fetch_fuel_prices(save=True)
    
    date_range = pd.date_range(config.START_DATE, config.END_DATE, freq="D")
    all_region_rows = []

    for region, country in config.COUNTRY_MAPPING.items():
        print(f"\n  → Processing Real Data for {region} ({country})...")
        iso = config.ISO_MAPPING.get(country)
        
        # A. ACLED Protests
        acled_df = acled_loader.fetch_acled_data(country, save=True)
        
        # B. World Bank Macro
        macro_df = macro_loader.fetch_macro_data(iso, save=False)
        
        # C. Align them
        aligned = balancer.align_datasets(
            region, country, iso, 
            acled_df, macro_df, fuel_df, 
            date_range
        )
        all_region_rows.append(aligned)
    
    print("\n[Complete] Aligned all regional data.")
    return pd.concat(all_region_rows, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description="Early Warning System for Civil Unrest")
    parser.add_argument("--mode", type=str, default="real", choices=["real", "synthetic"],
                        help="Execution mode (default: real)")
    args = parser.parse_args()

    print("=" * 70)
    print("  EARLY WARNING SYSTEM FOR CIVIL UNREST")
    print(f"  Pipeline Execution Mode: {args.mode.upper()}")
    print("=" * 70)

    start_time = time.time()

    # 1. Data Ingestion
    mode = args.mode
    if mode == "real":
        try:
            full_data = run_real_pipeline()
        except Exception as e:
            print(f"  ⚠ Real-world data ingestion failed ({e}).")
            print("  → Falling back to synthetic mode for demonstration.")
            mode = "synthetic"
            
    if mode == "synthetic":
        synthetic_obj = synthetic_generator.generate_all_data(save=True)
        full_data = synthetic_obj["full"]

    # 2. Feature Engineering
    print("\n[2/7] Engineering features...")
    features_df = engineer.engineer_features(full_data, save=True)

    # 3. Sentiment Analysis
    print("\n[3/7] Running sentiment analysis...")
    sentiment_df = sentiment.run_full_sentiment_pipeline(features_df, save=True)

    # 4. Training Predictive Model
    print("\n[4/7] Training Predictive Model...")
    xgb_results = xgboost_model.run_xgboost_pipeline(features_df, save=True)

    # 5. Fitting VAR models
    print("\n[5/7] Fitting VAR models...")
    var_results = var_model.run_var_pipeline(features_df, save=True)

    # 6. Running causal discovery
    print("\n[6/7] Running causal discovery...")
    causal_results = causal_discovery.run_causal_pipeline(features_df, save=True)

    # 7. Computing risk scores
    print("\n[7/7] Computing risk scores...")
    risk_summary = risk_scorer.compute_risk_scores(
        features_df, xgb_results, var_results, causal_results, save=True
    )

    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE")
    print(f"  Time elapsed: {elapsed:.1f}s")
    print(f"  Output directory: {config.RESULTS_DIR}")
    print("=" * 70)
    print("\n  → Launch dashboard: streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
