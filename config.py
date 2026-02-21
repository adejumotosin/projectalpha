"""
Central configuration for the Early Warning System.
"""
import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "output" / "data"
MODEL_DIR = PROJECT_ROOT / "output" / "models"
RESULTS_DIR = PROJECT_ROOT / "output" / "results"

for d in [DATA_DIR, MODEL_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Regions ────────────────────────────────────────────────────────────────────
REGIONS = [
    "North-Central",
    "South-East",
    "West-Coast",
    "East-Highland",
    "Capital-Metro",
    "Southern-Delta",
    "North-West",
    "Central-Plateau",
]

# ── Date Range ─────────────────────────────────────────────────────────────────
START_DATE = "2022-01-01"
END_DATE = "2025-12-31"

# ── XGBoost Hyperparameters ────────────────────────────────────────────────────
XGBOOST_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "gamma": 0.1,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "scale_pos_weight": 2.0,   # compensate for class imbalance
    "eval_metric": "logloss",
    "random_state": 42,
}

# ── VAR Model ──────────────────────────────────────────────────────────────────
VAR_MAX_LAGS = 8
VAR_IC = "aic"  # information criterion for lag selection

# ── Risk Thresholds ────────────────────────────────────────────────────────────
RISK_THRESHOLDS = {
    "LOW": 0.25,
    "MODERATE": 0.50,
    "HIGH": 0.75,
    # anything above HIGH → CRITICAL
}

# ── Ensemble Weights ──────────────────────────────────────────────────────────
ENSEMBLE_WEIGHTS = {
    "xgboost": 0.50,
    "var": 0.25,
    "causal": 0.25,
}

# ── Sentiment Model ───────────────────────────────────────────────────────────
SENTIMENT_MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
SENTIMENT_BATCH_SIZE = 32

# ── Feature Engineering ────────────────────────────────────────────────────────
ROLLING_WINDOWS = [7, 14, 30]
LAG_PERIODS = [1, 7, 14, 30]

# ── Random Seed ────────────────────────────────────────────────────────────────
SEED = 42

# ── Real World Integration ─────────────────────────────────────────────────────
from dotenv import load_dotenv
load_dotenv()

ACLED_EMAIL = os.getenv("ACLED_EMAIL")
ACLED_KEY = os.getenv("ACLED_KEY")
ACLED_PASSWORD = os.getenv("ACLED_PASSWORD")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")

# Mapping for demonstration countries
# We'll map our synthetic regions to real countries for the "Real" mode
COUNTRY_MAPPING = {
    "North-Central": "Nigeria",
    "South-East": "Sudan",
    "West-Coast": "Colombia",
    "East-Highland": "Ethiopia",
    "Capital-Metro": "France",
    "Southern-Delta": "Pakistan",
    "North-West": "Pakistan",
    "Central-Plateau": "Kenya",
}

ISO_MAPPING = {
    "Nigeria": "NGA",
    "Sudan": "SDN",
    "Colombia": "COL",
    "Ethiopia": "ETH",
    "France": "FRA",
    "Pakistan": "PAK",
    "Kenya": "KEN",
}
