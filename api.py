#!/usr/bin/env python3
"""
Minimal REST API wrapping the same reconciliation engine used by cli.py.
No duplicated logic — this is a thin transport layer.

Run:
    uvicorn api:app --reload

Try:
    GET /reconciliation
    GET /reconciliation?use_llm_notes=true&use_llm_explanations=false
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI

from reconcile.models import load_invoices, load_payments, load_notes
from reconcile.matcher import reconcile
from reconcile.notes_parser import parse_notes_regex, parse_notes_llm
from reconcile.explain import explain

app = FastAPI(title="Base Labs Reconciliation Assistant", version="0.1.0")

DATA_DIR = Path(__file__).parent / "data"


@app.get("/reconciliation")
def get_reconciliation(use_llm_notes: bool = False, use_llm_explanations: bool = True):
    invoices = load_invoices(DATA_DIR / "invoices.csv")
    payments = load_payments(DATA_DIR / "payments.csv")
    notes = load_notes(DATA_DIR / "notes.json")

    note_parser = parse_notes_llm if use_llm_notes else parse_notes_regex
    results, unused_payments = reconcile(invoices, payments, notes, note_parser=note_parser)

    rows = [
        {
            "invoice_id": r.invoice_id,
            "matched_payment_ids": r.matched_payment_ids,
            "status": r.status,
            "confidence": r.confidence,
            "remaining_balance": r.remaining_balance,
            "suggested_action": r.suggested_action,
            "explanation": explain(r, use_llm=use_llm_explanations),
        }
        for r in results
    ]
    rows += [
        {
            "invoice_id": None,
            "matched_payment_ids": [p.payment_id],
            "status": "Unmatched",
            "confidence": 0.0,
            "remaining_balance": None,
            "suggested_action": "Investigate — no invoice reference could be matched",
            "explanation": f"Payment {p.payment_id} from '{p.payer_name}' did not match any invoice.",
        }
        for p in unused_payments
    ]
    return rows


@app.get("/health")
def health():
    return {"status": "ok"}
