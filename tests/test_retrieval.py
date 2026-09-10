import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.retrieval import HistoricalRetriever, check_near_duplicates

MESSAGES = [
    "my battery drains fast",
    "the app crashes on launch",
    "wifi disconnects randomly",
]
RESPONSES = [
    "Please DM us your iOS version.",
    "Please DM us which app and device.",
    "Please DM us your router model.",
]


def test_retrieve_returns_top_k_sorted_by_similarity():
    retriever = HistoricalRetriever().fit(MESSAGES, RESPONSES)
    results = retriever.retrieve("battery life is bad", top_k=2)
    assert len(results) <= 2
    if len(results) == 2:
        assert results[0]["similarity"] >= results[1]["similarity"]


def test_retrieve_on_empty_index_returns_empty_list():
    retriever = HistoricalRetriever().fit([], [])
    assert retriever.retrieve("anything") == []


def test_check_near_duplicates_flags_high_similarity():
    evidence = [{"customer_message": "x", "historical_response": "y", "similarity": 0.99}]
    assert check_near_duplicates("x", evidence) is True


def test_check_near_duplicates_false_when_no_evidence():
    assert check_near_duplicates("x", []) is False
