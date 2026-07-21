"""
Turns free-text operational notes into structured flags we can use in the
rule-based matcher.

Two implementations, same output schema:

  - parse_notes_regex(): deterministic, zero dependencies, always available.
    This is the DEFAULT and the safety net.

  - parse_notes_llm(): asks Claude to do the same extraction from messier,
    less predictable text. Used opportunistically; any failure (no API key,
    network error, bad JSON back) falls back to parse_notes_regex() for that
    note. The matcher never sees a broken/partial result.

Why split it this way: note text in the real world won't always say
"applied a 10 USD early payment discount" so cleanly. An LLM generalizes to
phrasing variance far better than regex. But we still want a guaranteed,
inspectable fallback so the pipeline is never truly black-box.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

from .models import Note


@dataclass
class NoteFlags:
    """Structured signal extracted from a single note."""
    related_invoice_id: str | None = None
    related_po: str | None = None
    duplicate_warning: bool = False
    partial_payment_hint: bool = False
    discount_amount: float | None = None
    typo_confirmed: bool = False
    manual_review_required: bool = False
    currency_warning: bool = False
    raw_text: str = ""
    source: str = ""


_INVOICE_ID_RE = re.compile(r"\bINV[-\s]?(\d{3,})\b", re.IGNORECASE)
_PO_RE = re.compile(r"\bPO[-\s]?(\d{3,})\b", re.IGNORECASE)


def _extract_invoice_id(text: str) -> str | None:
    m = _INVOICE_ID_RE.search(text)
    return f"INV-{m.group(1)}" if m else None


def _extract_po(text: str) -> str | None:
    m = _PO_RE.search(text)
    return f"PO-{m.group(1)}" if m else None


def _extract_discount(text: str) -> float | None:
    # e.g. "applied a 10 USD early payment discount"
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:usd|mxn|eur)?\s*(?:early payment )?discount", text, re.IGNORECASE)
    return float(m.group(1)) if m else None


def parse_notes_regex(notes: list[Note]) -> list[NoteFlags]:
    """Deterministic rule-based extraction. This is the safety net."""
    results = []
    for note in notes:
        text = note.text
        low = text.lower()
        results.append(
            NoteFlags(
                related_invoice_id=_extract_invoice_id(text),
                related_po=_extract_po(text),
                duplicate_warning=any(k in low for k in ["twice", "duplicate", "accidentally sent the same"]),
                partial_payment_hint="partial" in low,
                discount_amount=_extract_discount(text),
                typo_confirmed="typo" in low,
                manual_review_required=any(k in low for k in ["manual", "manually reviewed", "verify before"]),
                currency_warning=any(k in low for k in ["eur", "should be manually reviewed", "normally invoices in"]),
                raw_text=text,
                source=note.source,
            )
        )
    return results


_LLM_SYSTEM_PROMPT = """You extract structured signals from short finance operations notes.
For the given note, return ONLY a JSON object (no prose, no markdown fences) with exactly these fields:
{
  "related_invoice_id": string or null (format "INV-1234"),
  "related_po": string or null (format "PO-1234"),
  "duplicate_warning": boolean,
  "partial_payment_hint": boolean,
  "discount_amount": number or null,
  "typo_confirmed": boolean,
  "manual_review_required": boolean,
  "currency_warning": boolean
}
Be conservative: only set a flag to true if the note clearly states it."""


def parse_notes_llm(notes: list[Note]) -> list[NoteFlags]:
    """
    Best-effort LLM extraction with per-note fallback to the regex parser.
    Requires ANTHROPIC_API_KEY in the environment. Never raises: any failure
    for a given note silently falls back to parse_notes_regex for that note.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return parse_notes_regex(notes)

    try:
        import anthropic
    except ImportError:
        return parse_notes_regex(notes)

    client = anthropic.Anthropic(api_key=api_key)
    regex_fallback = {n.text: nf for n, nf in zip(notes, parse_notes_regex(notes))}
    results = []

    for note in notes:
        try:
            resp = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=300,
                system=_LLM_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": note.text}],
            )
            text_out = "".join(
                block.text for block in resp.content if getattr(block, "type", None) == "text"
            ).strip()
            text_out = re.sub(r"^```json|```$", "", text_out.strip(), flags=re.MULTILINE).strip()
            data = json.loads(text_out)
            results.append(
                NoteFlags(
                    related_invoice_id=data.get("related_invoice_id"),
                    related_po=data.get("related_po"),
                    duplicate_warning=bool(data.get("duplicate_warning", False)),
                    partial_payment_hint=bool(data.get("partial_payment_hint", False)),
                    discount_amount=data.get("discount_amount"),
                    typo_confirmed=bool(data.get("typo_confirmed", False)),
                    manual_review_required=bool(data.get("manual_review_required", False)),
                    currency_warning=bool(data.get("currency_warning", False)),
                    raw_text=note.text,
                    source=note.source,
                )
            )
        except Exception:
            # Any failure (network, auth, malformed JSON) -> deterministic fallback
            results.append(regex_fallback[note.text])

    return results
