"""
scripts/tune_thresholds.py

Grid-searches config.INTENT_CONFIDENCE_THRESHOLD and
config.SIMILARITY_THRESHOLD against data/processed/dev_labeled.csv --
NEVER against the golden set -- and reports the best combination by
escalation F1. This is the "tune thresholds using a development split,
not the golden test set" step the assignment asks for, now that a real
dev split with enough examples actually exists.

The chosen values are printed for you to copy into src/config.py by hand
(kept manual, not auto-written, so a config change is always an explicit,
visible commit, not a silent side effect of running a script).

Usage:
    python scripts/tune_thresholds.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from src import config, escalation
from src.classifier import TfidfLogRegClassifier
from src.retrieval import HistoricalRetriever


def main():
    dev = pd.read_csv(config.PROCESSED_DIR / "dev_labeled.csv")
    dev["should_escalate"] = dev["should_escalate"].astype(bool)

    clf = TfidfLogRegClassifier.load()
    retriever = HistoricalRetriever.load()

    confidences, similarities, messages = [], [], []
    for msg in dev["customer_message"]:
        _, conf = clf.predict_with_confidence(msg)
        evidence = retriever.retrieve(msg, top_k=config.RETRIEVAL_TOP_K)
        sim = evidence[0]["similarity"] if evidence else 0.0
        confidences.append(conf)
        similarities.append(sim)
        messages.append(msg)

    y_true = dev["should_escalate"].tolist()

    results = []
    for conf_t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        for sim_t in [0.15, 0.2, 0.25, 0.3, 0.35, 0.4]:
            preds = [
                escalation.decide_escalation(c, s, m, conf_t, sim_t)[0]
                for c, s, m in zip(confidences, similarities, messages)
            ]
            f1 = f1_score(y_true, preds, zero_division=0)
            precision = precision_score(y_true, preds, zero_division=0)
            recall = recall_score(y_true, preds, zero_division=0)
            results.append({"conf_t": conf_t, "sim_t": sim_t, "f1": f1, "precision": precision, "recall": recall})

    best_f1 = max(results, key=lambda r: r["f1"])
    high_recall = [r for r in results if r["recall"] >= 0.75]
    best_high_recall = max(high_recall, key=lambda r: r["precision"]) if high_recall else None

    print(f"[tune_thresholds] dev set n={len(dev)}, true escalation rate={sum(y_true)}/{len(y_true)}")
    print(f"[tune_thresholds] current config: confidence={config.INTENT_CONFIDENCE_THRESHOLD}, "
          f"similarity={config.SIMILARITY_THRESHOLD}")
    print(f"[tune_thresholds] best-F1 point: confidence={best_f1['conf_t']}, similarity={best_f1['sim_t']} "
          f"-> F1={best_f1['f1']:.2f} precision={best_f1['precision']:.2f} recall={best_f1['recall']:.2f}")
    if best_high_recall:
        print(f"[tune_thresholds] best precision among recall>=0.75 points: "
              f"confidence={best_high_recall['conf_t']}, similarity={best_high_recall['sim_t']} "
              f"-> F1={best_high_recall['f1']:.2f} precision={best_high_recall['precision']:.2f} "
              f"recall={best_high_recall['recall']:.2f}")
    else:
        print("[tune_thresholds] no grid point reached recall>=0.75 on this dev split.")
    print("[tune_thresholds] update INTENT_CONFIDENCE_THRESHOLD / SIMILARITY_THRESHOLD "
          "in src/config.py by hand if you want to adopt one of these -- see REPORT.md for "
          "why a support agent may prefer the high-recall point over the raw best-F1 point.")


if __name__ == "__main__":
    main()
