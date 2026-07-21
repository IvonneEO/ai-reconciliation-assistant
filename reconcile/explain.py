"""
Turns a ReconciliationResult's factual `reasoning` (already plain English,
produced deterministically by matcher.py) into operator-friendly prose.

This is intentionally the ONLY place an LLM touches the output text, and it
never sees the raw invoice/payment table — only the already-decided status,
confidence, and the structured reasoning string. It cannot change the
decision, only how it's phrased. If the API is unavailable, the
deterministic `reasoning` string produced by the matcher is used as-is: it
is already a valid, factual explanation, just less conversational.
"""
from __future__ import annotations

import os

from .matcher import ReconciliationResult

_SYSTEM_PROMPT = """You write one-sentence, plain-English explanations for a finance
back-office operator reviewing an automated invoice/payment reconciliation result.
You are given the status, confidence, and the factual reasoning that already produced
that status. Rephrase it clearly and concisely (1-2 sentences). Do not change any facts,
numbers, or the status. Do not invent information not present in the input."""


def explain(result: ReconciliationResult, use_llm: bool = True) -> str:
    if not use_llm:
        return result.reasoning

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return result.reasoning

    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        user_msg = (
            f"Status: {result.status}\n"
            f"Confidence: {result.confidence}\n"
            f"Reasoning: {result.reasoning}"
        )
        resp = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=150,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
        )
        text_out = "".join(
            block.text for block in resp.content if getattr(block, "type", None) == "text"
        ).strip()
        return text_out if text_out else result.reasoning
    except Exception:
        # Network error, auth error, rate limit, etc. -> safe deterministic fallback.
        return result.reasoning
