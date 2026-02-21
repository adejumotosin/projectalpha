"""
Transformer-based sentiment analysis module.

Uses a pre-trained DistilBERT model fine-tuned on SST-2 to score
synthetic social media texts, then aggregates daily sentiment per region.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
from typing import Optional, Any

# Standard project root discovery
root = Path(__file__).resolve().parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import config

# ── Synthetic Text Generator ──────────────────────────────────────────────────

PROTEST_TEMPLATES = [
    "People are furious about rising {topic}. Protests expected in {region}.",
    "Massive demonstrations against {topic} policies in {region}.",
    "Citizens demand action on {topic}. Streets filled with angry protesters.",
    "Unrest growing as {topic} crisis deepens in {region}.",
    "{region} on edge as {topic} situation worsens. Tensions high.",
    "Breaking: clashes reported over {topic} in {region}.",
    "Workers strike over {topic} grievances in {region}.",
    "Community outrage over {topic} reaches boiling point in {region}.",
]

NEUTRAL_TEMPLATES = [
    "Government announces new {topic} policy measures for {region}.",
    "Economic report shows mixed {topic} indicators in {region}.",
    "{region} authorities reviewing {topic} regulations.",
    "Experts discuss {topic} trends affecting {region}.",
    "New data released on {topic} conditions in {region}.",
    "Officials meet to address {topic} concerns in {region}.",
]

POSITIVE_TEMPLATES = [
    "Great progress on {topic} reform in {region}! Communities celebrate.",
    "{region} sees improvement in {topic} conditions. Optimism grows.",
    "Successful {topic} initiative launched in {region}. Citizens pleased.",
    "Positive developments: {topic} outlook brightens in {region}.",
    "{region} praised for handling of {topic} challenges effectively.",
]

TOPICS = ["fuel prices", "inflation", "unemployment", "food costs",
          "housing", "wages", "corruption", "public services"]


def generate_synthetic_texts(
    dates: pd.DatetimeIndex,
    region: str,
    stress_series: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Generate synthetic social media texts correlated with stress levels.
    Higher stress → more protest-related texts.
    """
    np.random.seed(hash(region) % 2**31)
    records = []

    # Correlate stress with negative sentiment
    effective_stress = stress_series if stress_series is not None else np.zeros(len(dates))
    
    for i, date in enumerate(dates):
        n_texts = np.random.randint(3, 8)
        # Using a scalar for comparison to satisfy linter
        stress_val = float(effective_stress[i]) if isinstance(effective_stress, np.ndarray) else 0.3

        for _ in range(n_texts):
            topic = np.random.choice(TOPICS)
            r = np.random.random()

            if r < stress_val * 0.6:  # protest text proportional to stress
                template = np.random.choice(PROTEST_TEMPLATES)
            elif r < 0.7:
                template = np.random.choice(NEUTRAL_TEMPLATES)
            else:
                template = np.random.choice(POSITIVE_TEMPLATES)

            text = template.format(topic=topic, region=region)
            records.append({"date": date, "region": region, "text": text})

    return pd.DataFrame(records)


def run_sentiment_analysis(
    df: pd.DataFrame,
    use_transformer: bool = True,
    save: bool = True,
) -> pd.DataFrame:
    """
    Run sentiment analysis on text data.

    Parameters
    ----------
    df : pd.DataFrame
        Must have columns: date, region, text
    use_transformer : bool
        If True, use HuggingFace transformer. If False, use simple heuristic.
    save : bool
        Save results to disk.

    Returns
    -------
    pd.DataFrame
        Daily aggregated sentiment per region.
    """
    if use_transformer:
        try:
            from transformers import pipeline as hf_pipeline
            print("  → Loading transformer model...")
            sentiment_pipe = hf_pipeline(
                "sentiment-analysis",
                model=config.SENTIMENT_MODEL_NAME,
                device=-1,  # CPU
                truncation=True,
                max_length=512,
            )
            return _run_transformer_analysis(df, sentiment_pipe, save)
        except Exception as e:
            print(f"  ⚠ Transformer failed ({e}), falling back to heuristic")
            return _run_heuristic_analysis(df, save)
    else:
        return _run_heuristic_analysis(df, save)


def _run_transformer_analysis(
    df: pd.DataFrame,
    sentiment_pipe,
    save: bool,
) -> pd.DataFrame:
    """Score texts using the transformer pipeline."""
    texts = df["text"].tolist()
    batch_size = config.SENTIMENT_BATCH_SIZE

    all_scores = []
    total = len(texts)
    print(f"  → Scoring {total:,} texts with transformer...")

    for i in range(0, total, batch_size):
        batch = texts[i : i + batch_size]
        results = sentiment_pipe(batch)
        for r in results:
            # Convert POSITIVE/NEGATIVE to 0-1 score
            if r["label"] == "POSITIVE":
                score = 0.5 + r["score"] * 0.5
            else:
                score = 0.5 - r["score"] * 0.5
            all_scores.append(score)

        if (i // batch_size) % 20 == 0:
            print(f"    ... {min(i + batch_size, total):,}/{total:,}")

    df = df.copy()
    df["transformer_score"] = all_scores
    return _aggregate_daily(df, "transformer_score", save)


def _run_heuristic_analysis(df: pd.DataFrame, save: bool) -> pd.DataFrame:
    """Simple keyword-based sentiment as fallback."""
    negative_words = {
        "furious", "protests", "angry", "unrest", "clashes", "crisis",
        "strike", "outrage", "boiling", "tensions", "demand", "worsens",
        "demonstrations",
    }
    positive_words = {
        "progress", "celebrate", "improvement", "optimism", "successful",
        "pleased", "praised", "brightens", "positive", "effectively",
    }

    def _score(text: str) -> float:
        words = set(text.lower().split())
        neg = len(words & negative_words)
        pos = len(words & positive_words)
        total = neg + pos
        if total == 0:
            return 0.5
        return 0.5 + 0.5 * (pos - neg) / total

    df = df.copy()
    df["transformer_score"] = df["text"].apply(_score)
    return _aggregate_daily(df, "transformer_score", save)


def _aggregate_daily(
    df: pd.DataFrame,
    score_col: str,
    save: bool,
) -> pd.DataFrame:
    """Aggregate text-level scores to daily-region level."""
    daily = (
        df.groupby(["date", "region"])
        .agg(
            sentiment_mean=(score_col, "mean"),
            sentiment_std=(score_col, "std"),
            sentiment_min=(score_col, "min"),
            sentiment_max=(score_col, "max"),
            text_count=(score_col, "count"),
        )
        .reset_index()
    )
    daily["sentiment_std"] = daily["sentiment_std"].fillna(0)
    daily["sentiment_range"] = daily["sentiment_max"] - daily["sentiment_min"]

    if save:
        out_path = config.DATA_DIR / "sentiment_analysis.csv"
        daily.to_csv(out_path, index=False)
        print(f"✓ Sentiment analysis saved to {out_path}")

    return daily


# ── Full Pipeline ──────────────────────────────────────────────────────────────

def run_full_sentiment_pipeline(
    feature_df: pd.DataFrame = None,
    use_transformer: bool = True,
    save: bool = True,
) -> pd.DataFrame:
    """
    Generate synthetic texts and run sentiment analysis.

    Parameters
    ----------
    feature_df : pd.DataFrame, optional
        If provided, uses stress_composite column to drive text generation.
    use_transformer : bool
        Whether to use transformer or heuristic.
    save : bool
        Save to disk.

    Returns
    -------
    pd.DataFrame
        Daily aggregated sentiment per region.
    """
    all_texts = []
    dates = pd.date_range(config.START_DATE, config.END_DATE, freq="D")

    for region in config.REGIONS:
        stress = None
        if feature_df is not None and "stress_composite" in feature_df.columns:
            region_data = feature_df[feature_df["region"] == region].sort_values("date")
            if len(region_data) == len(dates):
                stress = region_data["stress_composite"].values
            else:
                stress = np.interp(
                    range(len(dates)),
                    range(len(region_data)),
                    region_data["stress_composite"].values,
                )

        texts = generate_synthetic_texts(dates, region, stress)
        all_texts.append(texts)
        print(f"  → Generated {len(texts):,} texts for {region}")

    all_df = pd.concat(all_texts, ignore_index=True)
    print(f"  → Total texts: {len(all_df):,}")

    return run_sentiment_analysis(all_df, use_transformer=use_transformer, save=save)


if __name__ == "__main__":
    result = run_full_sentiment_pipeline(use_transformer=False)
    print(f"\nSentiment shape: {result.shape}")
    print(result.head())
