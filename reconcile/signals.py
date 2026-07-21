"""
Computes independent, inspectable signals for a single (invoice, payment)
candidate pair. Each signal is cheap to compute and cheap to explain on its
own — the scoring/classification step (matcher.py) is what combines them.

Keeping signals independent and named (instead of one opaque score) is what
lets a finance operator, or you in a live interview, point at *why* a status
was assigned.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from rapidfuzz import fuzz

from .models import Invoice, Payment
from .notes_parser import NoteFlags

_DIGITS_RUN_RE = re.compile(r"\d{3,}")


@dataclass
class PairSignals:
    invoice_id: str
    payment_id: str
    id_reference_match: bool       # invoice ID number appears in payment reference
    po_reference_match: bool       # PO number appears in payment reference
    vendor_similarity: float       # 0-1, rapidfuzz token_sort_ratio normalized
    currency_match: bool
    amount_delta: float            # payment.amount - invoice.amount (can be negative)
    amount_exact: bool             # within $0.01
    note_flags: NoteFlags | None   # note linked to this invoice/PO, if any


def _digits(text: str) -> str | None:
    """Extract the first run of 3+ digits, e.g. 'INV1002' or 'PO-8893' -> '1002' / '8893'."""
    m = _DIGITS_RUN_RE.search(text)
    return m.group(0) if m else None


def compute_pair_signals(
    invoice: Invoice,
    payment: Payment,
    notes_by_invoice: dict[str, NoteFlags],
    notes_by_po: dict[str, NoteFlags],
) -> PairSignals:
    inv_num = _digits(invoice.invoice_id)
    po_num = _digits(invoice.po_number)
    ref = payment.reference or ""
    ref_digit_runs = set(re.findall(r"\d{3,}", ref))

    # Digit-run comparison instead of \b-anchored regex: "INV1002" has no word
    # boundary between letters and digits, so a naive \b1002\b would miss it.
    id_reference_match = inv_num in ref_digit_runs
    po_reference_match = po_num in ref_digit_runs

    vendor_similarity = fuzz.token_sort_ratio(invoice.vendor, payment.payer_name) / 100.0

    currency_match = invoice.currency == payment.currency
    amount_delta = round(payment.amount - invoice.amount, 2)
    amount_exact = abs(amount_delta) < 0.01

    note_flags = notes_by_invoice.get(invoice.invoice_id) or notes_by_po.get(invoice.po_number)

    return PairSignals(
        invoice_id=invoice.invoice_id,
        payment_id=payment.payment_id,
        id_reference_match=id_reference_match,
        po_reference_match=po_reference_match,
        vendor_similarity=round(vendor_similarity, 3),
        currency_match=currency_match,
        amount_delta=amount_delta,
        amount_exact=amount_exact,
        note_flags=note_flags,
    )


def is_plausible_candidate(sig: PairSignals) -> bool:
    """
    Cheap pre-filter before scoring: a pair only becomes a "candidate" if it
    has at least one structural link (ID/PO reference or decent vendor
    similarity). This keeps the matcher from scoring all N x M pairs as
    equally meaningful and keeps Unmatched payments out of every invoice's
    candidate list.
    """
    return (
        sig.id_reference_match
        or sig.po_reference_match
        or sig.vendor_similarity >= 0.55
    )
