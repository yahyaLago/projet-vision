"""Tests des règles de date, de montant et de facture."""

import pytest

from src.extraction_rules import (
    REGEX_SPECS,
    extract_fields,
    find_invoice,
    normalize_amount,
    normalize_date,
)
from src.ocr import lines_from_text
from src.utils import load_config


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("12/03/2024", "2024-03-12"),
        ("3-1-24", "2024-01-03"),
        ("07.11.2023", "2023-11-07"),
        ("12 Jan 2024", "2024-01-12"),
        ("3 janvier 2024", "2024-01-03"),
        ("1er mars 2024", "2024-03-01"),
        ("02/13/2024", "2024-02-13"),
        ("31/02/2024", None),
        ("page 12", None),
    ],
)
def test_dates(raw: str, expected: str | None) -> None:
    assert normalize_date(raw, day_first=True) == expected


def test_month_first_mode() -> None:
    assert normalize_date("04/05/2024", day_first=False) == "2024-04-05"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("12.50", "12.50"),
        ("99,90", "99.90"),
        ("1,234.56", "1234.56"),
        ("1.234,50", "1234.50"),
        ("1 234,50", "1234.50"),
        ("12", None),
        ("75002", None),
        ("INV-100", None),
    ],
)
def test_amounts(raw: str, expected: str | None) -> None:
    assert normalize_amount(raw) == expected


@pytest.mark.parametrize(
    "spec_name", ["date_numeric", "date_text", "amount", "invoice"]
)
def test_documented_examples(spec_name: str) -> None:
    spec = next(item for item in REGEX_SPECS if item.name == spec_name)
    for sample in spec.positive:
        assert _matches(spec_name, sample), sample
    for sample in spec.negative:
        assert not _matches(spec_name, sample), sample


def test_total_prefers_grand_total_over_subtotal() -> None:
    text = "SUBTOTAL 10.00\nTOTAL 12.50"
    fields = extract_fields(lines_from_text(text), load_config())
    assert fields["total"].value == "12.50"


def test_receipt_rules() -> None:
    text = "\n".join(
        [
            "ACME CORPORATION",
            "FACTURE N INV-2024-015",
            "12/03/2024",
            "12 RUE DE LA PAIX 75002 PARIS",
            "MERCI",
            "TOTAL 12.50",
        ]
    )
    fields = extract_fields(lines_from_text(text), load_config())
    assert fields["company"].value == "ACME CORPORATION"
    assert fields["date"].value == "2024-03-12"
    assert fields["total"].value == "12.50"
    assert "RUE DE LA PAIX" in (fields["address"].value or "")
    assert fields["invoice_number"].value == "INV-2024-015"


def _matches(kind: str, sample: str) -> bool:
    if kind == "date_numeric":
        return normalize_date(sample) is not None and any(
            char.isdigit() for char in sample
        )
    if kind == "date_text":
        return normalize_date(sample) is not None and any(
            char.isalpha() for char in sample
        )
    if kind == "amount":
        return normalize_amount(sample) is not None
    return find_invoice(sample) is not None
