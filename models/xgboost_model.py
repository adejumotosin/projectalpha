"""
HistGradientBoosting model for protest prediction (Lightweight replacement for XGBoost).

Implements time-aware train/test splitting, model training with
hyperparameters from config, feature importance extraction, and
comprehensive metrics reporting.
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
import sys
import pickle
from typing import Dict, Any, Optional, Tuple

from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix,
)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance # This was missing in the provided snippet but is used later

# Standard project root discovery
root = Path(__file__).resolve().parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import config


# Columns to exclude from features
EXCLUDE_COLS = {"date", "region", "protest"}


def prepare_data(df: pd.DataFrame) -> tuple:
    """
    Prepare feature matrix and labels from engineered DataFrame.
    Uses time-based splitting to prevent future leakage.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Separate features and labels
    feature_cols = [c for c in df.columns if c not in EXCLUDE_COLS]
    X = df[feature_cols].copy()
    y = df["protest"].astype(int)

    # One-hot encode region
    # Scikit-learn HistGradientBoosting handles categorical data natively if specified,
    # but one-hot encoding is easier for a drop-in replacement.
    X = pd.get_dummies(X, columns=["region"] if "region" in X.columns else [], drop_first=True)

    # Replace inf with NaN, then fill
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)

    # Time-based split: last 20% of data for testing
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    dates_test = df["date"].iloc[split_idx:]

    return X_train, X_test, y_train, y_test, feature_cols, dates_test


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> HistGradientBoostingClassifier:
    """Train HistGradientBoosting classifier."""
    # Map XGBoost-style params to Scikit-Learn if needed, 
    # but for this prototype we'll use sensible defaults.
    model = HistGradientBoostingClassifier(
        max_iter=config.XGBOOST_PARAMS.get("n_estimators", 100),
        max_depth=config.XGBOOST_PARAMS.get("max_depth", 6),
        learning_rate=config.XGBOOST_PARAMS.get("learning_rate", 0.1),
        random_state=config.SEED,
    )

    model.fit(X_train, y_train)

    return model


def evaluate_model(
    model: HistGradientBoostingClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """Compute comprehensive evaluation metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "auc_roc": roc_auc_score(y_test, y_prob),
        "f1": f1_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }
    return metrics


def get_feature_importances(
    model: HistGradientBoostingClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_names: list,
) -> pd.DataFrame:
    """Extract feature importances using permutation importance (since HistGB doesn't provide them directly)."""
    # HistGradientBoosting doesn't have .feature_importances_ attribute like XGBoost
    # We'll use permutation importance as a robust alternative.
    print("  → Computing permutation importance (this may take a moment)...")
    r = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=config.SEED)
    
    importances = r.importances_mean
    fi = pd.DataFrame({
        "feature": X_test.columns.tolist(),
        "importance": importances,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    
    # Normalize to sum to 1 for consistency with dashboard expectations
    fi["importance"] = fi["importance"] / fi["importance"].sum()
    fi["cumulative"] = fi["importance"].cumsum()
    return fi


def predict_probabilities(
    model: HistGradientBoostingClassifier,
    X: pd.DataFrame,
) -> np.ndarray:
    """Get protest probabilities for input data."""
    X_clean = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    return model.predict_proba(X_clean)[:, 1]


# ── Full Pipeline ──────────────────────────────────────────────────────────────

def run_xgboost_pipeline(
    df: pd.DataFrame,
    save: bool = True,
) -> dict:
    """
    Full pipeline using Scikit-Learn's HistGradientBoosting.

    Parameters
    ----------
    df : pd.DataFrame
        Engineered features with 'protest' column.
    save : bool
        Save model and results to disk.

    Returns
    -------
    dict with keys: model, predictions, probabilities, metrics,
                    feature_importances, X_test, y_test, dates_test
    """
    print("  → Preparing data...")
    X_train, X_test, y_train, y_test, feature_cols, dates_test = prepare_data(df)
    print(f"    Train: {len(X_train):,} | Test: {len(X_test):,}")
    print(f"    Features: {X_train.shape[1]}")
    print(f"    Protest rate — train: {y_train.mean():.2%}, test: {y_test.mean():.2%}")

    print("  → Training HistGradientBoosting (Lightweight substitute)...")
    model = train_model(X_train, y_train, X_test, y_test)

    print("  → Evaluating...")
    metrics = evaluate_model(model, X_test, y_test)
    print(f"    AUC-ROC: {metrics['auc_roc']:.4f}")
    print(f"    F1:      {metrics['f1']:.4f}")
    print(f"    Prec:    {metrics['precision']:.4f}")
    print(f"    Recall:  {metrics['recall']:.4f}")

    fi = get_feature_importances(model, X_test, y_test, list(X_train.columns))
    print(f"  → Top 10 features:")
    for _, row in fi.head(10).iterrows():
        print(f"    {row['feature']}: {row['importance']:.4f}")

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    if save:
        model_path = config.MODEL_DIR / "xgboost_model.pkl" # Keep filename same for dashboard
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        fi.to_csv(config.RESULTS_DIR / "feature_importances.csv", index=False)
        pd.DataFrame(metrics["classification_report"]).to_csv(
            config.RESULTS_DIR / "classification_report.csv"
        )
        print(f"✓ Model saved to {model_path}")

    return {
        "model": model,
        "predictions": predictions,
        "probabilities": probabilities,
        "metrics": metrics,
        "feature_importances": fi,
        "X_test": X_test,
        "y_test": y_test,
        "dates_test": dates_test,
    }


if __name__ == "__main__":
    from data.synthetic_generator import generate_all_data
    from features.engineer import engineer_features

    data = generate_all_data(save=False)
    eng = engineer_features(data["full"], save=False)
    results = run_xgboost_pipeline(eng, save=False)
    print("\n✓ Pipeline completed successfully")
