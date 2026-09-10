"""
src/bootstrap_labeler.py

A fully transparent, rule-based (NOT another ML/LLM model) heuristic for
drafting candidate intent + escalation labels at a scale where reading
every single message individually isn't practical in one sitting.

This exists ONLY to give a human reviewer a fast starting point. Every
label it produces is written with label_source="heuristic_bootstrap_
needs_human_review" wherever it's used, and the assignment's own rule
applies in full: this must never be presented as "hand-labelled." See
DECISIONS.md and REPORT.md Section 5.

The rules are intentionally simple and inspectable -- a reviewer can read
this file top to bottom and know exactly why any given label was assigned,
which is the whole point of using keyword rules instead of another
black-box model to do the pre-labeling.
"""

from __future__ import annotations

import re

_ACCOUNT_KEYWORDS = [
    "password", "log in", "login", "log-in", "sign in", "verify",
    "verification code", "2 step", "two-step", "two factor", "locked out",
    "can't access", "cant access", "reset my", "removed from acct",
    "removed from my account",
]
_BILLING_KEYWORDS = [
    "refund", "charged", "charge", "money back", "billing", "overcharged",
    "debited", "credit card", "price is", "price was", "how much do i pay",
    "took £", "took $", "taken from my account",
]
_DAMAGE_KEYWORDS = [
    "damaged", "broken", "defective", "ripped", "torn", "stained",
    "wrong item", "looks bad", "doesn't work", "does not work",
    "not working", "faulty", "cracked",
]
_DELIVERY_KEYWORDS = [
    "deliver", "delivery", "shipment", "shipping", "package", "parcel",
    "courier", "tracking", "arrived", "stolen", "left on my doorstep",
    "never received", "not received", "out for delivery", "ofd",
]
_COMPLAINT_KEYWORDS = [
    "disgrace", "poor customer service", "rude", "ignoring", "no one bothers",
    "on hold", "worst", "shame on", "insulting", "condescension",
    "consumer court", "ridiculous", "unacceptable", "terrible service",
]
_SENSITIVE_ESCALATE_KEYWORDS = [
    "fraud", "unauthorized", "lawsuit", "lawyer", "legal", "court",
    "hacked", "stolen card", "data breach", "gdpr",
]


def _contains_any(text: str, keywords: list[str]) -> bool:
    lowered = text.lower()
    return any(kw in lowered for kw in keywords)


def draft_intent(text: str) -> str:
    """Cascade of keyword checks, most-specific first. Falls back to
    order_status_inquiry, the catch-all for anything that doesn't match a
    more specific pattern (matches how it was defined in
    data/intent_definitions.json).
    """
    if _contains_any(text, _ACCOUNT_KEYWORDS):
        return "account_access"
    if _contains_any(text, _BILLING_KEYWORDS):
        return "refund_or_billing"
    if _contains_any(text, _DAMAGE_KEYWORDS):
        return "product_quality_damage"
    if _contains_any(text, _DELIVERY_KEYWORDS):
        return "delivery_issue"
    if _contains_any(text, _COMPLAINT_KEYWORDS):
        return "service_complaint"
    return "order_status_inquiry"


def draft_should_escalate(text: str, intent: str) -> tuple[bool, str]:
    """Draft escalation label. Deliberately conservative and simple --
    the real escalation DECISION at inference time is src/escalation.py's
    rule chain; this is only for populating a golden-set ground-truth
    column a human will review.
    """
    if _contains_any(text, _SENSITIVE_ESCALATE_KEYWORDS):
        return True, "Sensitive/legal language in message"
    if intent == "account_access":
        return True, "Account-specific issue likely needs identity verification"
    shouting = len(re.findall(r"[A-Z]{4,}", text)) >= 2 or text.count("!") >= 3
    if shouting:
        return True, "High-intensity/escalated customer sentiment (heuristic: repeated caps/exclamations)"
    return False, ""
