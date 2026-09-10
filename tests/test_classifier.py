import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.classifier import MajorityBaseline, TfidfLogRegClassifier

TEXTS = [
    "my battery drains so fast",
    "battery life is terrible since the update",
    "app keeps crashing on launch",
    "the app freezes every few minutes",
]
LABELS = ["battery_issue", "battery_issue", "app_crash_freeze", "app_crash_freeze"]


def test_majority_baseline_always_predicts_most_common_label():
    model = MajorityBaseline().fit(TEXTS, LABELS)
    preds = model.predict(["anything", "something else"])
    assert all(p == model.majority_label for p in preds)


def test_tfidf_logreg_trains_and_predicts_known_label():
    model = TfidfLogRegClassifier().fit(TEXTS, LABELS)
    preds = model.predict(["battery draining quickly"])
    assert preds[0] in {"battery_issue", "app_crash_freeze"}


def test_tfidf_logreg_predict_with_confidence_returns_valid_label_and_float():
    model = TfidfLogRegClassifier().fit(TEXTS, LABELS)
    label, confidence = model.predict_with_confidence("my app crashed again")
    assert label in {"battery_issue", "app_crash_freeze"}
    assert 0.0 <= confidence <= 1.0
