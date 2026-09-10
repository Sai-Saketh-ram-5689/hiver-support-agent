"""
Escalation is a small chain of interpretable rules, not a learned model --
so it can be explained line-by-line live in an interview and so its
thresholds can be justified in words, not just by a number that happened
to score well.

Order of checks matters: sensitive-keyword and empty-evidence checks fire
before the numeric thresholds so the reason reported is the most
specific/useful one, not just "confidence was low".
"""

from __future__ import annotations

from src import config


def decide_escalation(
    intent_confidence: float,
    top_similarity: float,
    message: str,
    intent_confidence_threshold: float = config.INTENT_CONFIDENCE_THRESHOLD,
    similarity_threshold: float = config.SIMILARITY_THRESHOLD,
) -> tuple[bool, str]:
    """Returns (needs_escalation, reason)."""
    lowered = message.lower()
    for kw in config.SENSITIVE_KEYWORDS:
        if kw in lowered:
            return True, f"Potentially sensitive issue (matched keyword: '{kw}')"

    if intent_confidence < intent_confidence_threshold:
        return True, (
            f"Low intent confidence ({intent_confidence:.2f} < "
            f"{intent_confidence_threshold:.2f})"
        )

    if top_similarity < similarity_threshold:
        return True, (
            f"No sufficiently similar historical resolution found "
            f"(top similarity {top_similarity:.2f} < {similarity_threshold:.2f})"
        )

    return False, ""
