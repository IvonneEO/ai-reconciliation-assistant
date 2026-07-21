"""
Tests for the core matching logic. These run against the sample dataset
provided by Base Labs, so they double as a regression check for the
documented expected behavior of each case (typo, partial, discount,
duplicate, currency mismatch, unmatched, weak-vendor).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reconcile.models import load_invoices, load_payments, load_notes
from reconcile.matcher import reconcile

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _run():
    invoices = load_invoices(DATA_DIR / "invoices.csv")
    payments = load_payments(DATA_DIR / "payments.csv")
    notes = load_notes(DATA_DIR / "notes.json")
    return reconcile(invoices, payments, notes)


def _by_id(results, invoice_id):
    return next(r for r in results if r.invoice_id == invoice_id)


def test_typo_in_payer_name_still_matches():
    results, _ = _run()
    r = _by_id(results, "INV-1001")
    assert r.status == "Matched"
    assert r.matched_payment_ids == ["PAY-9001"]
    assert r.confidence > 0.9


def test_partial_payment_flagged_correctly():
    results, _ = _run()
    r = _by_id(results, "INV-1003")
    assert r.status == "Partial Match"
    assert r.remaining_balance == 1300.0


def test_discount_explains_underpayment_as_full_match():
    results, _ = _run()
    r = _by_id(results, "INV-1005")
    assert r.status == "Matched"
    assert r.remaining_balance == 0.0


def test_duplicate_payment_flagged_suspicious():
    results, _ = _run()
    r = _by_id(results, "INV-1007")
    assert r.status == "Suspicious"
    assert set(r.matched_payment_ids) == {"PAY-9007", "PAY-9008"}


def test_currency_mismatch_flagged_suspicious():
    results, _ = _run()
    r = _by_id(results, "INV-1008")
    assert r.status == "Suspicious"


def test_unknown_payer_name_needs_review_despite_correct_po():
    results, _ = _run()
    r = _by_id(results, "INV-1004")
    assert r.status == "Needs Review"


def test_unlinked_payment_is_reported_unmatched():
    _, unused = _run()
    unused_ids = {p.payment_id for p in unused}
    assert "PAY-9010" in unused_ids


def test_every_invoice_gets_exactly_one_result():
    results, _ = _run()
    invoice_ids = [r.invoice_id for r in results]
    assert len(invoice_ids) == len(set(invoice_ids)) == 8


def test_no_payment_double_counted_across_invoices():
    results, unused = _run()
    all_used = [pid for r in results for pid in r.matched_payment_ids]
    # PAY-9007 and PAY-9008 both belong to the same invoice (duplicate case),
    # so we check global list has no id assigned to two DIFFERENT invoices.
    seen = {}
    for r in results:
        for pid in r.matched_payment_ids:
            assert pid not in seen, f"{pid} claimed by both {seen.get(pid)} and {r.invoice_id}"
            seen[pid] = r.invoice_id
