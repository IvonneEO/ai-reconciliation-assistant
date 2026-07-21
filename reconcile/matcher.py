"""
Rule-based invoice/payment reconciliation engine.

DESIGN PRINCIPLE (per the assessment brief): the LLM never decides a match.
Everything in this file is deterministic Python you can step through with a
debugger. The LLM (explain.py) only narrates a decision that has already
been made here. This file is what you defend line-by-line in the interview.

Decision tree, in priority order, per invoice:
  1. No structural candidates                -> Unmatched
  2. Two+ full-amount candidates (duplicate signature) -> Suspicious
  3. Currency flagged as wrong by a linked note -> Suspicious
  4. Delta fully explained by a note's discount  -> Matched (discount)
  5. Exact amount + solid vendor identity       -> Matched
  6. Exact amount but weak vendor identity       -> Needs Review
  7. Underpaid (partial)                        -> Partial Match / Needs Review
  8. Overpaid, unexplained                      -> Needs Review
  9. Only weak fuzzy signal, no reference match  -> Needs Review
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .models import Invoice, Payment, Note
from .notes_parser import NoteFlags, parse_notes_regex
from .signals import PairSignals, compute_pair_signals, is_plausible_candidate

VENDOR_SIMILARITY_STRONG = 0.55
AMOUNT_TOLERANCE = 0.01


@dataclass
class ReconciliationResult:
    invoice_id: str
    matched_payment_ids: list[str]
    status: str                     # Matched | Partial Match | Needs Review | Unmatched | Suspicious
    confidence: float
    remaining_balance: float
    suggested_action: str
    reasoning: str                  # structured, factual — the LLM turns this into prose
    signals_used: list[PairSignals] = field(default_factory=list)


def _link_notes_to_invoices(
    invoices: list[Invoice], notes_flags: list[NoteFlags]
) -> tuple[dict[str, NoteFlags], dict[str, NoteFlags]]:
    """
    Links each parsed note to an invoice, by (in priority order): explicit
    invoice_id in the note, explicit PO in the note, or a vendor name
    mentioned in the note text. Returns two lookup dicts for convenience.
    """
    by_invoice: dict[str, NoteFlags] = {}
    by_po: dict[str, NoteFlags] = {}

    vendor_lookup = {inv.vendor.lower(): inv for inv in invoices}

    for nf in notes_flags:
        if nf.related_invoice_id:
            by_invoice[nf.related_invoice_id] = nf
            continue
        if nf.related_po:
            by_po[nf.related_po] = nf
            continue
        # Fallback: does the note text mention a known vendor name?
        low = nf.raw_text.lower()
        for vendor_name, inv in vendor_lookup.items():
            if vendor_name in low:
                by_invoice[inv.invoice_id] = nf
                break

    return by_invoice, by_po


def reconcile(
    invoices: list[Invoice],
    payments: list[Payment],
    notes: list[Note],
    note_parser=parse_notes_regex,
) -> tuple[list[ReconciliationResult], list[Payment]]:
    """
    Returns (results per invoice, payments never used by any invoice).
    `note_parser` is injectable so callers can swap parse_notes_regex for
    parse_notes_llm without touching this function.
    """
    notes_flags = note_parser(notes)
    notes_by_invoice, notes_by_po = _link_notes_to_invoices(invoices, notes_flags)

    results: list[ReconciliationResult] = []
    used_payment_ids: set[str] = set()

    for invoice in invoices:
        pair_signals = [
            compute_pair_signals(invoice, p, notes_by_invoice, notes_by_po)
            for p in payments
        ]
        candidates = [
            (p, s) for p, s in zip(payments, pair_signals) if is_plausible_candidate(s)
        ]

        result = _classify(invoice, candidates)
        results.append(result)
        used_payment_ids.update(result.matched_payment_ids)

    unused_payments = [p for p in payments if p.payment_id not in used_payment_ids]
    return results, unused_payments


def _classify(invoice: Invoice, candidates: list[tuple[Payment, PairSignals]]) -> ReconciliationResult:
    # Structural candidates: linked via invoice ID or PO number, not just fuzzy vendor name.
    # This is the bar for "plausibly the same transaction" vs. "coincidentally similar text".
    strong = [(p, s) for p, s in candidates if s.id_reference_match or s.po_reference_match]

    # --- 1. No structural evidence at all ---
    if not strong:
        if not candidates:
            reason = "No payment references this invoice's ID, PO number, or a similar vendor name."
        else:
            reason = "Only weak vendor-name similarity found; no ID or PO reference match."
        return ReconciliationResult(
            invoice_id=invoice.invoice_id,
            matched_payment_ids=[],
            status="Unmatched",
            confidence=0.0 if not candidates else 0.3,
            remaining_balance=invoice.amount,
            suggested_action="Await payment or investigate missing reference",
            reasoning=reason,
            signals_used=[s for _, s in candidates],
        )

    # --- 2. Duplicate-payment signature: 2+ candidates that would EACH fully cover the invoice ---
    full_amount_candidates = [(p, s) for p, s in strong if s.amount_exact and s.currency_match]
    if len(full_amount_candidates) >= 2:
        note = next((s.note_flags for _, s in full_amount_candidates if s.note_flags), None)
        confirmed = bool(note and note.duplicate_warning)
        return ReconciliationResult(
            invoice_id=invoice.invoice_id,
            matched_payment_ids=[p.payment_id for p, _ in full_amount_candidates],
            status="Suspicious",
            confidence=0.85 if confirmed else 0.7,
            remaining_balance=0.0,
            suggested_action="Manual review required — likely duplicate payment",
            reasoning=(
                f"{len(full_amount_candidates)} payments each independently match the full "
                f"invoice amount ({invoice.amount} {invoice.currency})."
                + (" An operational note confirms a suspected duplicate send." if confirmed else "")
            ),
            signals_used=[s for _, s in strong],
        )

    # From here on we work off the single best structural candidate (highest vendor similarity).
    best_payment, best_sig = max(strong, key=lambda ps: ps[1].vendor_similarity)

    # --- 3. Currency mismatch explicitly flagged by an operational note ---
    if not best_sig.currency_match and best_sig.note_flags and best_sig.note_flags.currency_warning:
        return ReconciliationResult(
            invoice_id=invoice.invoice_id,
            matched_payment_ids=[best_payment.payment_id],
            status="Suspicious",
            confidence=0.7,
            remaining_balance=invoice.amount,
            suggested_action="Manual review required — currency mismatch flagged by ops note",
            reasoning=(
                f"Payment currency ({best_payment.currency}) differs from invoice currency "
                f"({invoice.currency}), and an operational note explicitly flags this vendor's "
                f"non-standard currency for manual review."
            ),
            signals_used=[s for _, s in strong],
        )

    # --- 4. Underpayment fully explained by a documented discount ---
    nf = best_sig.note_flags
    if (
        best_sig.currency_match
        and nf
        and nf.discount_amount is not None
        and abs(best_sig.amount_delta + nf.discount_amount) < AMOUNT_TOLERANCE
    ):
        return ReconciliationResult(
            invoice_id=invoice.invoice_id,
            matched_payment_ids=[best_payment.payment_id],
            status="Matched",
            confidence=0.93,
            remaining_balance=0.0,
            suggested_action="Auto-match (discount applied)",
            reasoning=(
                f"Payment is {abs(best_sig.amount_delta)} {invoice.currency} short of the invoice "
                f"amount, exactly matching a {nf.discount_amount} {invoice.currency} discount "
                f"documented in an operational note."
            ),
            signals_used=[s for _, s in strong],
        )

    # --- 5 & 6. Exact amount match ---
    if best_sig.currency_match and best_sig.amount_exact:
        if best_sig.vendor_similarity >= VENDOR_SIMILARITY_STRONG:
            confidence = round(min(0.97, 0.85 + 0.15 * best_sig.vendor_similarity), 2)
            typo_note = " (a known payer-name typo is documented)" if nf and nf.typo_confirmed else ""
            return ReconciliationResult(
                invoice_id=invoice.invoice_id,
                matched_payment_ids=[best_payment.payment_id],
                status="Matched",
                confidence=confidence,
                remaining_balance=0.0,
                suggested_action="Auto-match",
                reasoning=(
                    f"Reference matches invoice ID/PO, amount and currency match exactly, and "
                    f"payer name is a strong match to vendor ({best_sig.vendor_similarity:.0%} similarity)"
                    f"{typo_note}."
                ),
                signals_used=[s for _, s in strong],
            )
        else:
            return ReconciliationResult(
                invoice_id=invoice.invoice_id,
                matched_payment_ids=[best_payment.payment_id],
                status="Needs Review",
                confidence=0.55,
                remaining_balance=0.0,
                suggested_action="Manual review — vendor identity unclear despite reference match",
                reasoning=(
                    f"Reference and amount match exactly, but payer name "
                    f"('{best_payment.payer_name}') is only {best_sig.vendor_similarity:.0%} "
                    f"similar to the invoice vendor ('{invoice.vendor}'). Confirm identity before "
                    f"auto-approving."
                ),
                signals_used=[s for _, s in strong],
            )

    # --- 7. Underpayment (partial) ---
    if best_sig.currency_match and best_sig.amount_delta < 0:
        remaining = round(invoice.amount - best_payment.amount, 2)
        hinted = bool(nf and nf.partial_payment_hint)
        return ReconciliationResult(
            invoice_id=invoice.invoice_id,
            matched_payment_ids=[best_payment.payment_id],
            status="Partial Match" if hinted else "Needs Review",
            confidence=0.85 if hinted else 0.5,
            remaining_balance=remaining,
            suggested_action="Keep invoice open" if hinted else "Manual review — confirm partial payment intent",
            reasoning=(
                f"Payment ({best_payment.amount} {best_payment.currency}) is less than the "
                f"invoice amount ({invoice.amount} {invoice.currency}); remaining balance is "
                f"{remaining} {invoice.currency}."
                + (" An operational note confirms this is a known partial payment." if hinted else
                   " No note confirms intent, so this should be verified before keeping the invoice open.")
            ),
            signals_used=[s for _, s in strong],
        )

    # --- 8. Overpayment, unexplained ---
    if best_sig.currency_match and best_sig.amount_delta > 0:
        return ReconciliationResult(
            invoice_id=invoice.invoice_id,
            matched_payment_ids=[best_payment.payment_id],
            status="Needs Review",
            confidence=0.5,
            remaining_balance=round(best_sig.amount_delta, 2) * -1,  # negative = overpaid
            suggested_action="Manual review — payment exceeds invoice amount",
            reasoning=(
                f"Payment ({best_payment.amount} {best_payment.currency}) exceeds the invoice "
                f"amount ({invoice.amount} {invoice.currency}) by {best_sig.amount_delta} with no "
                f"documented reason (e.g. surcharge, over-payment to be refunded)."
            ),
            signals_used=[s for _, s in strong],
        )

    # --- 9. Fallback ---
    return ReconciliationResult(
        invoice_id=invoice.invoice_id,
        matched_payment_ids=[best_payment.payment_id],
        status="Needs Review",
        confidence=0.4,
        remaining_balance=invoice.amount,
        suggested_action="Manual review — ambiguous signals",
        reasoning="Structural reference found but signals did not clearly resolve to a known pattern.",
        signals_used=[s for _, s in strong],
    )
