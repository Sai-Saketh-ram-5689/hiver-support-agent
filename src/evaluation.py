"""
Reusable evaluation functions. scripts/evaluate.py is the CLI that calls
these against data/golden/golden_set.csv; kept separate so tests can import
the metric functions directly without needing a saved model on disk.
"""

from __future__ import annotations

import json
import re
from typing import Optional

import numpy as np
import requests
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)

from src import config
from src.response import ANTHROPIC_URL, ANTHROPIC_MODEL, _extract_json


def classification_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    labels = sorted(set(y_true) | set(y_pred))
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "per_class_report": classification_report(
            y_true, y_pred, labels=labels, zero_division=0, output_dict=True
        ),
        "n": len(y_true),
    }


def escalation_metrics(y_true: list[bool], y_pred: list[bool]) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "n": len(y_true),
    }


def _format_evidence_for_judge(evidence: list[dict]) -> str:
    if not evidence:
        return "(no similar historical examples found)"
    return "\n".join(
        f"- \"{e['customer_message']}\" -> \"{e['historical_response']}\" (similarity={e['similarity']:.2f})"
        for e in evidence
    )


def judge_reply(customer_message: str, evidence: list[dict], reply: str) -> Optional[dict]:
    """Calls the LLM judge if a key is available. Returns None (not a fake
    score) if there is no key -- callers must handle None by reporting
    'Not measured in this prototype', never by fabricating a number.
    """
    if not (config.LLM_AVAILABLE and config.ANTHROPIC_API_KEY):
        return None

    template = config.JUDGE_PROMPT_PATH.read_text()
    prompt = template.format(
        customer_message=customer_message,
        evidence=_format_evidence_for_judge(evidence),
        reply=reply,
    )
    headers = {
        "x-api-key": config.ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    body = {"model": ANTHROPIC_MODEL, "max_tokens": 300, "messages": [{"role": "user", "content": prompt}]}
    resp = requests.post(ANTHROPIC_URL, headers=headers, json=body, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    raw = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    return _extract_json(raw)


def judge_human_agreement(pairs: list[tuple[float, float]]) -> dict:
    """pairs: list of (llm_score, human_score) on the SAME scale (e.g. 1-5
    'overall' mapped to 0/1, or a numeric dimension). Only reports what was
    actually computed from `pairs` -- returns an explicit 'not_measured'
    flag if pairs is empty rather than inventing a number.
    """
    if not pairs:
        return {"not_measured": True, "reason": "No human-audited scores available in this run."}

    llm = np.array([p[0] for p in pairs], dtype=float)
    human = np.array([p[1] for p in pairs], dtype=float)

    exact = float(np.mean(llm == human))
    within_1 = float(np.mean(np.abs(llm - human) <= 1))
    if len(pairs) >= 2 and np.std(llm) > 0 and np.std(human) > 0:
        pearson = float(np.corrcoef(llm, human)[0, 1])
    else:
        pearson = None

    return {
        "not_measured": False,
        "n": len(pairs),
        "exact_agreement": exact,
        "within_1_point_agreement": within_1,
        "pearson_correlation": pearson,
    }


def near_duplicate_report(golden_messages: list[str], corpus_messages: list[str], threshold: float = 0.97) -> dict:
    """Flags golden messages that are (near-)identical to something already
    in the retrieval corpus -- a leakage smell, not a hard failure. See
    REPORT.md, 'Evaluation leakage'.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    if not corpus_messages or not golden_messages:
        return {"n_flagged": 0, "flagged": []}

    vec = TfidfVectorizer().fit(golden_messages + corpus_messages)
    g_matrix = vec.transform(golden_messages)
    c_matrix = vec.transform(corpus_messages)
    sims = cosine_similarity(g_matrix, c_matrix)
    max_sims = sims.max(axis=1)

    flagged = [
        {"golden_message": golden_messages[i], "max_similarity_to_corpus": float(max_sims[i])}
        for i in range(len(golden_messages))
        if max_sims[i] >= threshold
    ]
    return {"n_flagged": len(flagged), "flagged": flagged}
