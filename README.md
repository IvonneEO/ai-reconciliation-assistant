# Reconciliation Assistant — Base Labs Take-Home

An AI-assisted assistant that helps a finance operator reconcile invoices
against payments using messy, real-world data (typos, partial payments,
discounts, duplicates, currency mismatches, missing references).

## Setup & running

```bash
pip install -r requirements.txt

# CLI (default output format)
python cli.py
# -> prints a table + writes reconciliation_output.json

# Optional flags
python cli.py --use-llm-notes            # use Claude to interpret notes.json instead of regex
python cli.py --no-llm-explanations      # skip Claude for explanations, use deterministic text

# Bonus: REST API
uvicorn api:app --reload
# GET http://127.0.0.1:8000/reconciliation

# Tests
pytest tests/ -v
```

To enable the real LLM features, set `ANTHROPIC_API_KEY` in your environment
(`export ANTHROPIC_API_KEY=sk-...`). **The tool works fully without it** —
every LLM call has a deterministic fallback, described below.

## Matching strategy

**The LLM never decides a match.** All classification logic in
`reconcile/matcher.py` is plain, deterministic Python. This was an explicit
requirement in the brief, and it's also just good practice for anything
touching money: a finance operator needs to be able to audit *why* a
decision was made, not trust a black box.

The pipeline has three layers:

1. **Signals** (`reconcile/signals.py`) — for each (invoice, payment) pair,
   compute independent, named signals: does the payment reference contain
   the invoice ID or PO number (digit-run comparison, robust to formatting
   like `INV1002` vs `INV-1002`), vendor/payer name similarity
   (`rapidfuzz.fuzz.token_sort_ratio`), currency match, and amount delta.

2. **Classification** (`reconcile/matcher.py`) — an explicit, ordered rule
   tree turns signals into one of five statuses. Priority order:
   1. No structural reference at all → `Unmatched`
   2. Two+ payments that would each *independently* cover the full invoice
      amount → `Suspicious` (duplicate-payment signature)
   3. Currency mismatch explicitly flagged by an ops note → `Suspicious`
   4. Underpayment exactly explained by a documented discount → `Matched`
   5. Exact amount + currency + strong vendor similarity → `Matched`
   6. Exact amount but weak vendor similarity (e.g. "Unknown Vendor") →
      `Needs Review` — a correct reference alone isn't enough to
      auto-approve if we can't confirm *who* actually paid
   7. Underpayment → `Partial Match` (if a note confirms intent) or
      `Needs Review` (if not)
   8. Unexplained overpayment → `Needs Review`

   Every branch returns a `reasoning` string built from the actual numbers
   involved — this is what a reviewer sees even if the LLM is completely
   disabled.

3. **Explanation** (`reconcile/explain.py`) — takes the already-decided
   status + reasoning and asks Claude to rephrase it as 1-2 operator-facing
   sentences. It cannot change the status, the confidence, or the facts —
   it only rephrases. If `ANTHROPIC_API_KEY` isn't set, or the call fails
   for any reason (network, rate limit, bad response), the deterministic
   `reasoning` string is used as-is. It's already valid plain English, just
   less polished.

## Where AI is used, and where it deliberately isn't

| Step | Rule-based | LLM-assisted |
|---|---|---|
| Deciding a match / status | ✅ always | ❌ never |
| Computing confidence score | ✅ always | ❌ never |
| Interpreting free-text notes (`notes.json`) | ✅ default (regex) | ✅ optional (`--use-llm-notes`), with automatic per-note fallback to regex |
| Writing the final explanation sentence | ✅ fallback | ✅ default |

Notes interpretation is the one place I'd genuinely want an LLM in
production: `parse_notes_regex` works on this sample because the phrasing
is fairly clean ("applied a 10 USD... discount"), but real ops notes are
messier ("gave them a small break on the invoice, ~$10 I think"). Regex
won't generalize; an LLM extracting the same structured schema
(`related_invoice_id`, `discount_amount`, `duplicate_warning`, etc.) will.
`notes_parser.parse_notes_llm()` implements this with a strict JSON-only
system prompt and falls back to the regex parser per-note on any failure —
so turning it on can only add coverage, never break the pipeline.

## Edge cases handled

- **Typo in payer name** (INV-1001 / PAY-9001, "ACME Logistcs"): reference
  + amount match is strong enough to auto-match despite the typo; the note
  confirming the typo is surfaced in the explanation but isn't required for
  the match itself.
- **Partial payment** (INV-1003): PO reference matches, amount is short —
  classified as `Partial Match` only because a note confirms intent;
  without that note it would be `Needs Review` instead (see "what I'd
  improve" below for why that threshold is a judgment call).
- **Discount** (INV-1005): a payment $10 short of the invoice is not simply
  "partial" — the shortfall exactly matches a documented discount, so it's
  treated as a full match with `remaining_balance: 0`.
- **Weak vendor identity despite correct reference** (INV-1004,
  "Unknown Vendor" paying the right PO for the right amount): flagged
  `Needs Review` rather than auto-matched. A correct number without a
  confirmed payer is exactly the kind of thing fraud/error slips through.
- **Duplicate payment** (INV-1007): two payments each fully cover the
  invoice. Detected structurally (two independent full-amount matches),
  confidence boosted because an ops note also flags it.
- **Currency mismatch** (INV-1008): payment is in EUR against a USD
  invoice. Even though the *numeric* amount matches, this is flagged
  `Suspicious`, not `Matched` — currency mismatches are exactly what an
  amount-only matcher would miss.
- **No invoice reference at all** (PAY-9010): reported as an unmatched
  payment (not silently dropped) so nothing disappears from the audit
  trail.

## What I'd improve with more time

- **Confidence calibration**: current confidence values are principled but
  hand-tuned per rule branch. With more data I'd calibrate them against
  actual operator overrides (did a human agree with `Needs Review` cases?).
- **Partial vs. Needs Review threshold**: right now, an underpayment only
  becomes `Partial Match` if a note explicitly confirms it; otherwise it's
  `Needs Review`. In practice I'd want a tolerance band (e.g. underpayment
  within 1-2% is probably a partial payment even without a note) instead of
  requiring a note every time.
- **Many-to-many matching**: the current matcher picks the single best
  structural candidate per invoice (plus the duplicate-detection special
  case). A production version should support N payments legitimately
  covering one invoice, and one payment split across multiple invoices.
- **Audit trail / manual review workflow**: persisting operator
  decisions (approve/reject/duplicate/resolved) with a timestamp and user,
  as mentioned in the optional bonuses — not built here due to the 6-hour
  timebox, but the `ReconciliationResult` dataclass is already the natural
  place to attach a `review_status` field for this.
- **LLM note interpretation as default**: I kept regex as the default for
  determinism and zero-dependency reliability, but in production I'd lean
  toward LLM-first with regex as fallback, given how varied real ops notes
  are.

## Project structure

```
reconcile/
  models.py        # Invoice / Payment / Note dataclasses + CSV/JSON loaders
  signals.py        # per-pair signal computation (reference match, fuzzy vendor match, amount delta)
  notes_parser.py    # notes.json -> structured flags (regex default, optional LLM)
  matcher.py         # the rule-based classification tree
  explain.py         # LLM (or fallback) rephrasing of the decision into prose
cli.py                # CLI entry point (table + JSON output)
api.py                # bonus: FastAPI GET /reconciliation
tests/test_matcher.py # 9 tests covering every case in the sample dataset
data/                  # sample invoices.csv, payments.csv, notes.json
```
