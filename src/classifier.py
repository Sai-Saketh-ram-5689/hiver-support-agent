"""
Two classifiers, on purpose (see DECISIONS.md):

  1. MajorityBaseline   -- the "trivial baseline" the assignment requires.
  2. TfidfLogRegClassifier -- the "simple baseline" (TF-IDF + Logistic
     Regression), which also serves as the actual intent classifier used
     by the agent.

Both expose train() / predict() / predict_proba() so evaluation.py can
treat them uniformly.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Optional

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src import config


class MajorityBaseline:
    """Always predicts the single most frequent training-set intent."""

    def __init__(self):
        self.majority_label: Optional[str] = None
        self.classes_: list[str] = []

    def fit(self, texts: list[str], labels: list[str]):
        counts = Counter(labels)
        self.majority_label = counts.most_common(1)[0][0]
        self.classes_ = sorted(counts.keys())
        return self

    def predict(self, texts: list[str]) -> list[str]:
        return [self.majority_label] * len(texts)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        # Confidence is definitionally 1.0 for the majority class, 0 elsewhere --
        # this is a trivial baseline, not a calibrated model.
        probs = np.zeros((len(texts), len(self.classes_)))
        idx = self.classes_.index(self.majority_label)
        probs[:, idx] = 1.0
        return probs


class TfidfLogRegClassifier:
    """TF-IDF vectorizer + multinomial Logistic Regression."""

    def __init__(
        self,
        max_features: int = config.TFIDF_MAX_FEATURES,
        ngram_range=config.TFIDF_NGRAM_RANGE,
        max_iter: int = config.LOGREG_MAX_ITER,
        seed: int = config.RANDOM_SEED,
    ):
        self.vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
        self.model = LogisticRegression(max_iter=max_iter, random_state=seed)
        self.classes_: list[str] = []

    def fit(self, texts: list[str], labels: list[str]):
        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, labels)
        self.classes_ = list(self.model.classes_)
        return self

    def predict(self, texts: list[str]) -> list[str]:
        X = self.vectorizer.transform(texts)
        return list(self.model.predict(X))

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        X = self.vectorizer.transform(texts)
        return self.model.predict_proba(X)

    def predict_with_confidence(self, text: str) -> tuple[str, float]:
        proba = self.predict_proba([text])[0]
        idx = int(np.argmax(proba))
        return self.classes_[idx], float(proba[idx])

    def save(self, path=config.CLASSIFIER_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path=config.CLASSIFIER_PATH) -> "TfidfLogRegClassifier":
        return joblib.load(path)
