import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.escalation import decide_escalation


def test_low_confidence_triggers_escalation():
    escalate, reason = decide_escalation(intent_confidence=0.1, top_similarity=0.9, message="hello")
    assert escalate is True
    assert "confidence" in reason.lower()


def test_low_similarity_triggers_escalation():
    escalate, reason = decide_escalation(intent_confidence=0.9, top_similarity=0.1, message="hello")
    assert escalate is True
    assert "similar" in reason.lower()


def test_sensitive_keyword_triggers_escalation_regardless_of_scores():
    escalate, reason = decide_escalation(intent_confidence=0.99, top_similarity=0.99, message="I will take legal action and this is fraud")
    assert escalate is True
    assert "sensitive" in reason.lower()


def test_high_confidence_and_similarity_auto_handles():
    escalate, reason = decide_escalation(intent_confidence=0.9, top_similarity=0.9, message="my app is slow")
    assert escalate is False
    assert reason == ""
