# src/sentiment.py
import os
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

def classify(text: str, analyzer: SentimentIntensityAnalyzer) -> str:
    if not isinstance(text, str) or not text.strip():
        return "neutral"
    sc = analyzer.polarity_scores(text)["compound"]
    return "positive" if sc >= 0.05 else "negative" if sc <= -0.05 else "neutral"

def run_sentiment(csv_in: str, text_col: str, csv_out: str):
    df = pd.read_csv(csv_in)
    if text_col not in df.columns:
        raise ValueError(f"Column '{text_col}' not found in dataset.")
    analyzer = SentimentIntensityAnalyzer()
    df["sentiment"] = df[text_col].apply(lambda t: classify(t, analyzer))
    os.makedirs(os.path.dirname(csv_out), exist_ok=True)
    df.to_csv(csv_out, index=False)
    print(f"[SENTIMENT] saved → {csv_out}")
    return df
