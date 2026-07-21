#!/usr/bin/env python3
"""
CLI entry point for the reconciliation assistant.

Usage:
    python cli.py
    python cli.py --data-dir data --output results.json
    python cli.py --use-llm-notes --no-llm-explanations
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from reconcile.models import load_invoices, load_payments, load_notes
from reconcile.matcher import reconcile
from reconcile.notes_parser import parse_notes_regex, parse_notes_llm
from reconcile.explain import explain


def build_output(results, unused_payments, use_llm_explanations: bool) -> list[dict]:
    rows = []
    for r in results:
        rows.append(
            {
                "invoice_id": r.invoice_id,
                "matched_payment_ids": r.matched_payment_ids,
                "status": r.status,
                "confidence": r.confidence,
                "remaining_balance": r.remaining_balance,
                "suggested_action": r.suggested_action,
                "explanation": explain(r, use_llm=use_llm_explanations),
            }
        )
    for p in unused_payments:
        rows.append(
            {
                "invoice_id": None,
                "matched_payment_ids": [p.payment_id],
                "status": "Unmatched",
                "confidence": 0.0,
                "remaining_balance": None,
                "suggested_action": "Investigate — no invoice reference could be matched",
                "explanation": (
                    f"Payment {p.payment_id} from '{p.payer_name}' "
                    f"({p.amount} {p.currency}, ref: '{p.reference}') did not match any "
                    f"invoice by ID, PO number, or vendor similarity."
                ),
            }
        )
    return rows


def print_table(rows: list[dict]) -> None:
    header = f"{'Invoice':<10} {'Payment(s)':<22} {'Status':<14} {'Conf.':<6} {'Balance':<10} {'Action'}"
    print(header)
    print("-" * len(header))
    for row in rows:
        inv = row["invoice_id"] or "-"
        pays = ",".join(row["matched_payment_ids"]) or "-"
        bal = row["remaining_balance"] if row["remaining_balance"] is not None else "-"
        print(f"{inv:<10} {pays:<22} {row['status']:<14} {row['confidence']:<6} {str(bal):<10} {row['suggested_action']}")
    print()
    for row in rows:
        print(f"[{row['invoice_id'] or ','.join(row['matched_payment_ids'])}] {row['explanation']}")


def main():
    parser = argparse.ArgumentParser(description="AI-assisted invoice/payment reconciliation")
    parser.add_argument("--data-dir", default="data", help="Directory with invoices.csv, payments.csv, notes.json")
    parser.add_argument("--output", default="reconciliation_output.json", help="Path to write JSON output")
    parser.add_argument("--use-llm-notes", action="store_true", help="Use Claude to interpret notes.json (falls back to regex if unavailable)")
    parser.add_argument("--no-llm-explanations", action="store_true", help="Disable Claude for explanations; use deterministic reasoning text")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    invoices = load_invoices(data_dir / "invoices.csv")
    payments = load_payments(data_dir / "payments.csv")
    notes = load_notes(data_dir / "notes.json")

    note_parser = parse_notes_llm if args.use_llm_notes else parse_notes_regex
    results, unused_payments = reconcile(invoices, payments, notes, note_parser=note_parser)

    rows = build_output(results, unused_payments, use_llm_explanations=not args.no_llm_explanations)

    print_table(rows)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f"\nJSON written to {args.output}")


if __name__ == "__main__":
    main()
