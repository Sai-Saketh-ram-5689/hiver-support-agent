"""
scripts/train.py

Trains:
  1. MajorityBaseline          (trivial baseline)
  2. TfidfLogRegClassifier     (simple baseline AND the model the agent uses)
  3. HistoricalRetriever       (TF-IDF retrieval index over the TRAIN split only)

Training data is data/processed/train_labeled.csv. data/golden/golden_set.csv
is NEVER used here -- it is held out entirely for scripts/evaluate.py. See
DECISIONS.md ("Why train/golden overlap was avoided even at this tiny scale")
for why this matters more, not less, when n is small.

Usage:
    python scripts/train.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src import config
from src.classifier import MajorityBaseline, TfidfLogRegClassifier
from src.retrieval import HistoricalRetriever


def main():
    train_path = config.PROCESSED_DIR / "train_labeled.csv"
    if not train_path.exists():
        raise FileNotFoundError(
            f"{train_path} not found. Run scripts/prepare_data.py, then label "
            "data/processed/train.csv (add intent/should_escalate/escalation_reason "
            "columns) and save it as train_labeled.csv before training."
        )
    train = pd.read_csv(train_path)
    texts = train["customer_message"].tolist()
    labels = train["intent"].tolist()

    print(f"[train] training on {len(texts)} labeled examples "
          f"({len(set(labels))} distinct intents: {sorted(set(labels))})")

    baseline = MajorityBaseline().fit(texts, labels)
    clf = TfidfLogRegClassifier().fit(texts, labels)

    # In-sample fit sanity check only -- NOT a generalization estimate.
    # The real test of the classifier is scripts/evaluate.py against the
    # held-out golden set.
    results = {}
    for name, model in [("majority_baseline", baseline), ("tfidf_logreg", clf)]:
        preds = model.predict(texts)
        results[name] = {
            "train_accuracy": accuracy_score(labels, preds),
            "train_macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
            "n_train": len(texts),
            "note": "in-sample fit check only, not a generalization estimate",
        }
        print(f"[train] {name} (in-sample): {results[name]}")

    clf.save()

    retriever = HistoricalRetriever().fit(
        train["customer_message"].tolist(), train["historical_response"].tolist()
    )
    retriever.save()

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.RESULTS_DIR / "train_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"[train] saved classifier -> {config.CLASSIFIER_PATH}")
    print(f"[train] saved retrieval index -> {config.RETRIEVAL_INDEX_PATH}")
    print(f"[train] saved metrics -> {config.RESULTS_DIR / 'train_metrics.json'}")


if __name__ == "__main__":
    main()
