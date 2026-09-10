"""
scripts/evaluate.py

Runs the trained agent against the held-out golden set and reports:
  - intent classification metrics (vs. majority baseline)
  - escalation decision metrics
  - reply generation (LLM if a key is available, fallback otherwise) +
    LLM-judge scoring if a key is available, else explicitly marked
    "not measured"
  - a near-duplicate / leakage check between golden messages and the
    retrieval corpus

Writes:
  results/evaluation.json         -- all metrics, machine-readable
  results/agent_outputs_on_golden.csv -- one row per golden example, for
                                          failure analysis
  results/confusion_matrix.png

Usage:
    python scripts/evaluate.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config, evaluation, escalation
from src.classifier import MajorityBaseline, TfidfLogRegClassifier
from src.retrieval import HistoricalRetriever


def plot_confusion_matrix(cm, labels, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Intent classifier confusion matrix (golden set)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i][j], ha="center", va="center",
                     color="white" if cm[i][j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    golden = pd.read_csv(config.GOLDEN_SET_PATH)
    golden["should_escalate"] = golden["should_escalate"].astype(bool)
    golden["context"] = golden["context"].fillna("")  # empty context round-trips as NaN through CSV
    if "excluded" in golden.columns:
        n_excluded = golden["excluded"].astype(bool).sum()
        if n_excluded:
            print(f"[evaluate] excluding {n_excluded} row(s) marked off-topic/junk during review")
        golden = golden[~golden["excluded"].astype(bool)].reset_index(drop=True)
    from src.agent import _load_selected_brand
    brand = _load_selected_brand()
    print(f"[evaluate] evaluating for brand: {brand}")
    print(f"[evaluate] loaded {len(golden)} golden examples "
          f"({golden['intent'].nunique()} intents)")

    train = pd.read_csv(config.PROCESSED_DIR / "train_labeled.csv")

    clf = TfidfLogRegClassifier.load()
    retriever = HistoricalRetriever.load()
    baseline = MajorityBaseline().fit(train["customer_message"].tolist(), train["intent"].tolist())

    # ---- Intent classification: baseline vs simple model, on golden ----
    y_true = golden["intent"].tolist()
    baseline_preds = baseline.predict(golden["customer_message"].tolist())
    clf_preds, clf_confidences = [], []
    for msg in golden["customer_message"]:
        pred, conf = clf.predict_with_confidence(msg)
        clf_preds.append(pred)
        clf_confidences.append(conf)

    baseline_metrics = evaluation.classification_metrics(y_true, baseline_preds)
    clf_metrics = evaluation.classification_metrics(y_true, clf_preds)

    print(f"[evaluate] majority baseline  -> accuracy={baseline_metrics['accuracy']:.2f} "
          f"macro_f1={baseline_metrics['macro_f1']:.2f}")
    print(f"[evaluate] tfidf+logreg       -> accuracy={clf_metrics['accuracy']:.2f} "
          f"macro_f1={clf_metrics['macro_f1']:.2f}")

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    import numpy as np
    plot_confusion_matrix(
        np.array(clf_metrics["confusion_matrix"]), clf_metrics["labels"],
        config.RESULTS_DIR / "confusion_matrix.png",
    )

    # ---- Escalation + reply generation, per golden example ----
    rows = []
    duplicate_flags = evaluation.near_duplicate_report(
        golden["customer_message"].tolist(), train["customer_message"].tolist()
    )

    from src import response as response_module

    for i, row in golden.iterrows():
        evidence = retriever.retrieve(row["customer_message"], top_k=config.RETRIEVAL_TOP_K)
        top_sim = evidence[0]["similarity"] if evidence else 0.0
        pred_intent, pred_conf = clf_preds[i], clf_confidences[i]

        pred_escalate, pred_reason = escalation.decide_escalation(
            intent_confidence=pred_conf, top_similarity=top_sim, message=row["customer_message"]
        )
        generated = response_module.generate_reply(
            customer_message=row["customer_message"],
            context=row.get("context", "") or "",
            intent=pred_intent,
            evidence=evidence,
            brand=brand,
        )
        judge_result = evaluation.judge_reply(row["customer_message"], evidence, generated["reply"])

        rows.append({
            "id": row["id"],
            "customer_message": row["customer_message"],
            "true_intent": row["intent"],
            "pred_intent": pred_intent,
            "pred_confidence": round(pred_conf, 3),
            "top_similarity": round(top_sim, 3),
            "true_should_escalate": row["should_escalate"],
            "pred_should_escalate": pred_escalate or generated.get("needs_escalation", False),
            "escalation_reason": pred_reason or generated.get("reason", ""),
            "generated_reply": generated["reply"],
            "generation_mode": generated.get("generation_mode"),
            "judge_overall": judge_result.get("overall") if judge_result else None,
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(config.RESULTS_DIR / "agent_outputs_on_golden.csv", index=False)

    esc_metrics = evaluation.escalation_metrics(
        out_df["true_should_escalate"].tolist(), out_df["pred_should_escalate"].tolist()
    )
    print(f"[evaluate] escalation -> accuracy={esc_metrics['accuracy']:.2f} "
          f"precision={esc_metrics['precision']:.2f} recall={esc_metrics['recall']:.2f}")

    llm_used = any(r["generation_mode"] == "llm" for r in rows)
    judge_scores_present = any(r["judge_overall"] is not None for r in rows)

    human_agreement = evaluation.judge_human_agreement([])  # no human audit collected in this run

    results = {
        "data_source_note": "Evaluated on the bundled real smoke-test sample (13 total pairs). "
                             "See REPORT.md 'What is misleading about my headline number' before "
                             "treating any of this as production-grade.",
        "golden_set_size": len(golden),
        "classification": {"majority_baseline": baseline_metrics, "tfidf_logreg": clf_metrics},
        "escalation": esc_metrics,
        "reply_generation": {
            "llm_used": llm_used,
            "generation_mode": "llm" if llm_used else "fallback (no LLM API key set in this run)",
        },
        "reply_quality_judge": {
            "measured": judge_scores_present,
            "note": None if judge_scores_present else "Not measured in this prototype: no LLM API key available in this run.",
        },
        "judge_human_agreement": human_agreement,
        "leakage_check": duplicate_flags,
    }
    with open(config.RESULTS_DIR / "evaluation.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"[evaluate] wrote results/evaluation.json, agent_outputs_on_golden.csv, confusion_matrix.png")


if __name__ == "__main__":
    main()
