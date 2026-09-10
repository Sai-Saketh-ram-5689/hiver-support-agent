"""
Deliberately not a vector database. TF-IDF + cosine similarity over the
training pool of historical (customer_message -> historical_response) pairs.
Transparent and small enough to explain in an interview: given a new
message, we vectorize it with the same TF-IDF space fit on the historical
customer messages, and return the top-k most similar past messages plus
their resolutions.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src import config


class HistoricalRetriever:
    def __init__(self, max_features: int = config.TFIDF_MAX_FEATURES):
        self.vectorizer = TfidfVectorizer(max_features=max_features)
        self.corpus_messages: list[str] = []
        self.corpus_responses: list[str] = []
        self._matrix = None

    def fit(self, customer_messages: list[str], historical_responses: list[str]):
        self.corpus_messages = list(customer_messages)
        self.corpus_responses = list(historical_responses)
        if not self.corpus_messages:
            self._matrix = None
        else:
            self._matrix = self.vectorizer.fit_transform(self.corpus_messages)
        return self

    def retrieve(self, message: str, top_k: int = config.RETRIEVAL_TOP_K) -> list[dict]:
        if self._matrix is None or self._matrix.shape[0] == 0:
            return []
        query_vec = self.vectorizer.transform([message])
        sims = cosine_similarity(query_vec, self._matrix)[0]
        top_idx = np.argsort(sims)[::-1][:top_k]
        return [
            {
                "customer_message": self.corpus_messages[i],
                "historical_response": self.corpus_responses[i],
                "similarity": float(sims[i]),
            }
            for i in top_idx
            if sims[i] > 0  # don't return pure noise matches
        ]

    def save(self, path=config.RETRIEVAL_INDEX_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path=config.RETRIEVAL_INDEX_PATH) -> "HistoricalRetriever":
        return joblib.load(path)


def check_near_duplicates(query: str, evidence: list[dict], threshold: float = 0.97) -> bool:
    """Flags when the top retrieved example is (near) identical to the query --
    a leakage smell worth surfacing in evaluation (see REPORT.md, section on
    evaluation leakage): if we retrieve the exact target and then say the
    response is "well grounded", that's not a fair test.
    """
    if not evidence:
        return False
    return evidence[0]["similarity"] >= threshold
