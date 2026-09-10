"""
The single public entry point: run_agent(customer_message, context).

Wires together classifier -> retrieval -> escalation check -> response
generation, and returns one flat dict. This is the function a demo, a
test, or an evaluator poking at the code in an interview should call.
"""

from __future__ import annotations

import json

from src import config, escalation, response
from src.classifier import TfidfLogRegClassifier
from src.retrieval import HistoricalRetriever


class SupportAgent:
    def __init__(self, classifier: TfidfLogRegClassifier, retriever: HistoricalRetriever, brand: str):
        self.classifier = classifier
        self.retriever = retriever
        self.brand = brand

    @classmethod
    def load(cls, brand: str) -> "SupportAgent":
        classifier = TfidfLogRegClassifier.load()
        retriever = HistoricalRetriever.load()
        return cls(classifier, retriever, brand)

    def run(self, customer_message: str, context: str = "") -> dict:
        intent, intent_confidence = self.classifier.predict_with_confidence(customer_message)
        evidence = self.retriever.retrieve(customer_message, top_k=config.RETRIEVAL_TOP_K)
        top_similarity = evidence[0]["similarity"] if evidence else 0.0

        needs_escalation, escalation_reason = escalation.decide_escalation(
            intent_confidence=intent_confidence,
            top_similarity=top_similarity,
            message=customer_message,
        )

        generated = response.generate_reply(
            customer_message=customer_message,
            context=context,
            intent=intent,
            evidence=evidence,
            brand=self.brand,
        )

        # The rule-based escalation check and the response generator's own
        # judgement can disagree (e.g. the LLM sees the evidence is
        # contradictory even though similarity/confidence looked fine).
        # We escalate if EITHER says so, and report the rule-based reason
        # first since it's the auditable one.
        final_escalate = needs_escalation or generated.get("needs_escalation", False)
        final_reason = escalation_reason or generated.get("reason") if final_escalate else None

        return {
            "intent": intent,
            "intent_confidence": round(intent_confidence, 3),
            "reply": generated["reply"],
            "needs_escalation": final_escalate,
            "escalation_reason": final_reason,
            "evidence": evidence,
            "generation_mode": generated.get("generation_mode", "fallback"),
        }


def _load_selected_brand(default: str = "AmazonHelp") -> str:
    """Reads the brand prepare_data.py actually selected, so the agent
    never silently defaults to a brand from a previous/different run."""
    if config.BRAND_SELECTION_PATH.exists():
        with open(config.BRAND_SELECTION_PATH) as f:
            return json.load(f).get("brand", default)
    return default


def run_agent(customer_message: str, context: str = "", brand: str = None) -> dict:
    """Convenience function matching the schema in the assignment spec."""
    import math
    if context is None or (isinstance(context, float) and math.isnan(context)):
        context = ""  # empty context can round-trip through CSV as NaN
    brand = brand or config.FORCED_BRAND or _load_selected_brand()
    agent = SupportAgent.load(brand)
    return agent.run(customer_message, context)
