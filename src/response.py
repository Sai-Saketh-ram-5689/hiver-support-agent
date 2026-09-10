"""
Response generation. Two paths, chosen automatically:

  * LLM path    -- used when config.LLM_AVAILABLE is True (an API key is set).
                   Calls Anthropic's Messages API with prompts/response.txt.
  * Fallback path -- used otherwise. Builds a short reply directly from the
                   single most similar historical response, and is clearly
                   labeled "fallback" in the output so it's never mistaken
                   for an LLM-grounded answer.

Per the assignment (and DECISIONS.md): the core pipeline must be runnable
and evaluable with zero API keys, so the fallback path is not an
afterthought -- it's what this repo actually runs by default.
"""

from __future__ import annotations

import json
import re

import requests

from src import config

ANTHROPIC_MODEL = "claude-sonnet-4-6"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"


def _format_evidence(evidence: list[dict]) -> str:
    if not evidence:
        return "(no similar historical examples found)"
    lines = []
    for i, ex in enumerate(evidence, 1):
        lines.append(
            f"{i}. [similarity={ex['similarity']:.2f}] "
            f"customer said: \"{ex['customer_message']}\" -> "
            f"support replied: \"{ex['historical_response']}\""
        )
    return "\n".join(lines)


def _extract_json(text: str) -> dict:
    """Robust-ish parser: model output should be pure JSON, but strip code
    fences / leading-trailing prose if a model adds them anyway."""
    text = text.strip()
    text = re.sub(r"^```json\s*|^```\s*|```$", "", text, flags=re.MULTILINE).strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in LLM output: {text[:200]!r}")
    return json.loads(match.group(0))


def _call_anthropic(prompt: str) -> str:
    headers = {
        "x-api-key": config.ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    body = {
        "model": ANTHROPIC_MODEL,
        "max_tokens": 400,
        "messages": [{"role": "user", "content": prompt}],
    }
    resp = requests.post(ANTHROPIC_URL, headers=headers, json=body, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return "".join(block.get("text", "") for block in data.get("content", []) if block.get("type") == "text")


def generate_reply(
    customer_message: str,
    context: str,
    intent: str,
    evidence: list[dict],
    brand: str,
) -> dict:
    """Returns {"reply": str, "confidence": str, "needs_escalation": bool,
    "reason": str, "generation_mode": "llm" | "fallback"}.
    """
    if config.LLM_AVAILABLE and config.ANTHROPIC_API_KEY:
        try:
            template = config.RESPONSE_PROMPT_PATH.read_text()
            prompt = template.format(
                brand=brand,
                customer_message=customer_message,
                context=context or "(none)",
                intent=intent,
                evidence=_format_evidence(evidence),
            )
            raw = _call_anthropic(prompt)
            parsed = _extract_json(raw)
            parsed["generation_mode"] = "llm"
            return parsed
        except Exception as exc:  # network/parse failure -> fall through to fallback
            print(f"[response] LLM call failed ({exc}); using fallback instead")

    return _fallback_reply(evidence)


def _fallback_reply(evidence: list[dict]) -> dict:
    if not evidence:
        return {
            "reply": (
                "Thanks for reaching out -- we don't have a closely similar past case to "
                "go on, so this is being passed to a teammate to take a proper look."
            ),
            "confidence": "low",
            "needs_escalation": True,
            "reason": "No similar historical example found; nothing safe to ground a reply in.",
            "generation_mode": "fallback",
        }

    best = evidence[0]
    return {
        "reply": f"[FALLBACK -- based on the most similar past case] {best['historical_response']}",
        "confidence": "medium" if best["similarity"] >= config.SIMILARITY_THRESHOLD else "low",
        "needs_escalation": best["similarity"] < config.SIMILARITY_THRESHOLD,
        "reason": (
            f"No LLM API key available; reused the closest historical response "
            f"(similarity={best['similarity']:.2f}) verbatim rather than inventing new wording."
        ),
        "generation_mode": "fallback",
    }
