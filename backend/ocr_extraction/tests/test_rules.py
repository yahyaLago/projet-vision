"""Tests des règles de date, de montant et de facture."""

import pytest

from src.extraction_rules import (
    REGEX_SPECS,
    extract_extra_fields,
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


def _french_receipt(total_line: str, cash_word: str = "Especes") -> str:
    return "\n".join(
        [
            "CRISTALINE 1.5L 0,60",
            "SAC TOILE DE JUTE 4,90",
            total_line,
            f"{cash_word} 50,00",
            "A RENDRE 14,31",
            "TOTAL TVA 2,42",
            "Telechargez l'application CARREFOUR",
            "13.12.2023 13:14 0132 220",
        ]
    )


def test_french_receipt_brand_total_and_vat_line() -> None:
    config = load_config()
    lines = lines_from_text(_french_receipt("6 ARTICLES TOTAL A PAYER 35,69"))
    fields = extract_fields(lines, config, method="rules")
    assert fields["company"].value == "Carrefour"
    assert fields["total"].value == "35.69"  # pas « TOTAL TVA 2,42 »
    assert fields["address"].value is None  # la ligne date/heure n'est pas une adresse


def test_total_from_cash_minus_change_when_total_line_is_unreadable() -> None:
    config = load_config()
    lines = lines_from_text(_french_receipt("6 ARTICLES TOTAL A PAYER", cash_word="Eareces"))
    assert extract_fields(lines, config, method="rules")["total"].value == "35.69"


def test_dashed_total_amount() -> None:
    config = load_config()
    lines = lines_from_text("ARTICLE 4,90\nTOTAL A PAYER 36-69.")
    assert extract_fields(lines, config, method="rules")["total"].value == "36.69"


def test_small_image_is_upscaled_large_one_untouched() -> None:
    import numpy as np

    from src.preprocessing import Preprocessor

    preprocessor = Preprocessor(load_config())
    small = np.zeros((516, 387, 3), dtype=np.uint8)
    assert preprocessor.upscale_small(small).shape[0] == 516 * 4
    large = np.zeros((1200, 800, 3), dtype=np.uint8)
    assert preprocessor.upscale_small(large) is large


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("67-12-2025 16:26 CAISSE 05", "2025-12-07"),  # 0 lu 6
        ("23-92-2623 11:49", "2023-02-23"),  # 0 lu 9 et 6
        ("07-49-2023 37:36", "2023-09-07"),  # 0 lu 4
        ("13:02,2024 17:16", "2024-02-13"),  # séparateurs mélangés
        ("13.21.2825 15:57", None),  # mois 01 ou 11 : ambigu, rien plutôt que faux
    ],
)
def test_damaged_dates_are_repaired(line: str, expected: str | None) -> None:
    fields = extract_fields(lines_from_text(f"MAGASIN\n{line}\nTOTAL 4,90"), load_config())
    assert fields["date"].value == expected


def test_year_out_of_range_is_rejected() -> None:
    assert normalize_date("23/06/2923") is None


def test_misread_cash_does_not_override_total_confirmed_by_items() -> None:
    text = "\n".join(
        [
            "PAIN DE MIE 6,02",
            "CHOCOLAT NOIR 31,53",
            "TOTAL A PAYER 37,55 EUR",
            "ESPECES 48,00",  # 40,00 mal lu
            "A RENDRE 2,45",
        ]
    )
    assert extract_fields(lines_from_text(text), load_config())["total"].value == "37.55"


def test_brand_with_one_wrong_letter_and_address_is_not_company() -> None:
    text = "45 BOULEVARD VOLTAIRE\n13001 MARSEILLE\nTOTAL 4,90\nA BIENTOT CHEZ LTDL"
    assert extract_fields(lines_from_text(text), load_config())["company"].value == "Lidl"


# --- Tickets marocains : dirham, mots-clés arabes -------------------------------


def test_moroccan_receipt_in_dirhams() -> None:
    text = "MARJANE MARKET\nRABAT\n12/05/2025 10:21\nLAIT 1L 7,50\nPAIN 1,20\nTOTAL 8,70 DH\nCARTE BANCAIRE"
    lines = lines_from_text(text)
    fields = extract_fields(lines, load_config())
    extras = extract_extra_fields(lines)
    assert fields["total"].value == "8.70"
    assert fields["company"].value == "Marjane"
    assert extras["currency"].value == "MAD"
    assert extras["payment_method"].value == "card"


def test_arabic_total_keyword_and_cash() -> None:
    text = "BIM\nCASABLANCA\n03/02/2026\nسكر 12,00\nزيت 25,50\nالمجموع 37,50 درهم\nنقدا 50,00"
    lines = lines_from_text(text)
    fields = extract_fields(lines, load_config())
    extras = extract_extra_fields(lines)
    assert fields["total"].value == "37.50"
    assert extras["currency"].value == "MAD"
    assert extras["payment_method"].value == "cash"


@pytest.mark.parametrize("line", ["TOTAL 10,00 MAD", "Montant 10,00 DHS", "10,00 Dirhams", "د.م. 10,00"])
def test_dirham_spellings(line: str) -> None:
    assert extract_extra_fields(lines_from_text(line))["currency"].value == "MAD"


def test_dh_inside_a_word_is_not_dirham() -> None:
    assert extract_extra_fields(lines_from_text("ADHESIF 2,00"))["currency"].value is None
