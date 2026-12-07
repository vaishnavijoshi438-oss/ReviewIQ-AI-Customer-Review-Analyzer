"""ReviewIQ NLP analysis pipeline.

The sentiment classifier is trained from the included labelled example set.
Emotion, aspect and topic labels are transparent keyword-based business signals,
not claims of human-level emotion understanding.
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import Iterable

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
TRAINING_FILE = ROOT / "data" / "training_examples.csv"
MODEL_FILE = ROOT / "models" / "sentiment_model.joblib"

ASPECT_KEYWORDS = {
    "Product Quality": ["quality", "durable", "broken", "damaged", "material", "defect", "works", "working"],
    "Price & Value": ["price", "cost", "expensive", "cheap", "value", "worth", "money", "overpriced"],
    "Delivery": ["delivery", "delivered", "shipping", "late", "arrived", "packaging", "courier"],
    "Customer Service": ["support", "service", "staff", "agent", "refund", "response", "help", "replacement"],
    "Ease of Use": ["easy", "difficult", "simple", "setup", "install", "interface", "instructions"],
}

EMOTION_KEYWORDS = {
    "Satisfaction": ["love", "excellent", "amazing", "perfect", "happy", "great", "fantastic", "pleased"],
    "Frustration": ["frustrated", "annoying", "disappointed", "terrible", "waste", "angry", "poor"],
    "Trust": ["reliable", "trusted", "consistent", "recommend", "dependable", "genuine"],
    "Confusion": ["confusing", "unclear", "complicated", "instructions", "understand", "difficult"],
    "Neutral": [],
}

TOPIC_KEYWORDS = {
    "Product Performance": ["performance", "works", "working", "battery", "quality", "durable", "broken"],
    "Delivery Experience": ["delivery", "shipping", "arrived", "late", "courier", "packaging"],
    "Pricing & Value": ["price", "cost", "expensive", "cheap", "value", "worth", "money"],
    "Support & Returns": ["support", "service", "refund", "return", "replacement", "response"],
    "Usability": ["easy", "difficult", "setup", "install", "interface", "instructions"],
}

def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", str(text).lower()))

def _keyword_label(text: str, mapping: dict[str, list[str]], fallback: str) -> str:
    words = _tokens(text)
    scores = {label: len(words.intersection(keys)) for label, keys in mapping.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] else fallback

def train_model(force: bool = False) -> Pipeline:
    if MODEL_FILE.exists() and not force:
        return joblib.load(MODEL_FILE)
    if not TRAINING_FILE.exists():
        raise FileNotFoundError(f"Training examples not found: {TRAINING_FILE}")
    training = pd.read_csv(TRAINING_FILE)
    required = {"review_text", "sentiment"}
    if not required.issubset(training.columns):
        raise ValueError("training_examples.csv must contain review_text and sentiment.")
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=12000, stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    model.fit(training["review_text"].fillna("").astype(str), training["sentiment"])
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    return model

def analyze_reviews(df: pd.DataFrame, model: Pipeline) -> pd.DataFrame:
    required = {"review_text"}
    if not required.issubset(df.columns):
        raise ValueError("Input data must contain a review_text column.")
    result = df.copy()
    texts = result["review_text"].fillna("").astype(str)
    result["sentiment"] = model.predict(texts)
    probabilities = model.predict_proba(texts)
    result["sentiment_confidence"] = probabilities.max(axis=1).round(4)
    result["emotion"] = texts.map(lambda x: _keyword_label(x, EMOTION_KEYWORDS, "Neutral"))
    result["aspect"] = texts.map(lambda x: _keyword_label(x, ASPECT_KEYWORDS, "General Feedback"))
    result["topic"] = texts.map(lambda x: _keyword_label(x, TOPIC_KEYWORDS, "Other"))
    result["review_length"] = texts.str.split().str.len()
    if "rating" in result.columns:
        result["rating"] = pd.to_numeric(result["rating"], errors="coerce")
    return result
