"""
Data models and loaders for the reconciliation engine.

Design note: we load everything into typed dataclasses instead of passing
raw pandas rows around. This keeps the matching logic (matcher.py) readable
and testable, and makes it obvious what fields are available at each step.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


@dataclass
class Invoice:
    invoice_id: str
    vendor: str
    invoice_date: str
    due_date: str
    currency: str
    amount: float
    po_number: str
    status: str


@dataclass
class Payment:
    payment_id: str
    payment_date: str
    payer_name: str
    currency: str
    amount: float
    reference: str


@dataclass
class Note:
    source: str
    text: str


def load_invoices(path: str | Path) -> list[Invoice]:
    df = pd.read_csv(path, dtype=str)
    df["amount"] = df["amount"].astype(float)
    return [Invoice(**row) for row in df.to_dict(orient="records")]


def load_payments(path: str | Path) -> list[Payment]:
    df = pd.read_csv(path, dtype=str)
    df["amount"] = df["amount"].astype(float)
    return [Payment(**row) for row in df.to_dict(orient="records")]


def load_notes(path: str | Path) -> list[Note]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [Note(source=n["source"], text=n["text"]) for n in raw]
