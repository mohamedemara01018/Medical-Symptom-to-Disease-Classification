"""Feature and model pipeline builders."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

try:
    from preprocessing import clean_text
except ImportError:  # Allows importing as src.features from project root.
    from .preprocessing import clean_text


def build_tfidf_vectorizer() -> TfidfVectorizer:
    """Create the TF-IDF vectorizer used by all classical ML models."""
    return TfidfVectorizer(
        preprocessor=clean_text,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )


class TextStatisticsTransformer(BaseEstimator, TransformerMixin):
    """Create simple numerical text features."""

    def fit(self, x, y=None):
        return self

    def transform(self, x):
        rows = []
        for text in x:
            value = str(text)
            words = value.split()
            rows.append(
                [
                    len(words),
                    len(value),
                    sum(char in ".,;:!?-" for char in value),
                    np.mean([len(word) for word in words]) if words else 0.0,
                ]
            )
        return np.asarray(rows, dtype=float)


def build_feature_union() -> FeatureUnion:
    """Combine TF-IDF features with word/character/punctuation statistics."""
    return FeatureUnion(
        [
            ("tfidf", build_tfidf_vectorizer()),
            (
                "stats",
                Pipeline(
                    [
                        ("text_stats", TextStatisticsTransformer()),
                        ("scale", StandardScaler()),
                    ]
                ),
            ),
        ]
    )


def build_model_pipelines() -> dict[str, Pipeline]:
    """Return candidate models for comparison."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("features", build_feature_union()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Linear SVM": Pipeline(
            [
                ("features", build_feature_union()),
                ("model", LinearSVC(class_weight="balanced", random_state=42)),
            ]
        ),
        "Multinomial Naive Bayes": Pipeline(
            [
                ("tfidf", build_tfidf_vectorizer()),
                ("model", MultinomialNB()),
            ]
        ),
        "K-Nearest Neighbors": Pipeline(
            [
                ("tfidf", build_tfidf_vectorizer()),
                ("select", SelectKBest(chi2, k=500)),
                ("model", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "Decision Tree": Pipeline(
            [
                ("tfidf", build_tfidf_vectorizer()),
                ("model", DecisionTreeClassifier(class_weight="balanced", random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("tfidf", build_tfidf_vectorizer()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "AdaBoost": Pipeline(
            [
                ("tfidf", build_tfidf_vectorizer()),
                ("model", AdaBoostClassifier(n_estimators=150, random_state=42)),
            ]
        ),
    }
