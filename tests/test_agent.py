import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from src import config
from src.agent import run_agent

pytestmark = pytest.mark.skipif(
    not config.CLASSIFIER_PATH.exists() or not config.RETRIEVAL_INDEX_PATH.exists(),
    reason="run `python scripts/prepare_data.py && python scripts/train.py` before this test",
)


def test_run_agent_returns_expected_schema():
    result = run_agent("My battery drains really fast after the update")
    for key in ["intent", "intent_confidence", "reply", "needs_escalation", "escalation_reason", "evidence"]:
        assert key in result
    assert isinstance(result["intent"], str)
    assert isinstance(result["intent_confidence"], float)
    assert isinstance(result["reply"], str) and len(result["reply"]) > 0
    assert isinstance(result["needs_escalation"], bool)
    assert isinstance(result["evidence"], list)


def test_run_agent_escalation_reason_present_when_escalating():
    result = run_agent("give me a refund immediately or I will sue")
    assert result["needs_escalation"] is True
    assert result["escalation_reason"]
