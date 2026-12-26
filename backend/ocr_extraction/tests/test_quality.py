"""Tests de la réparation OCR, des noms d'articles sur deux lignes et du
contrôle de cohérence articles + remises = total."""

import pytest

from src.extraction_rules import (
    check_consistency,
    extract_items_and_discounts,
    repair_ocr_text,
)
from src.extractor import InformationExtractor
from src.ocr import lines_from_text
from src.utils import load_config

# Ticket SROIE n° 150 tel que lu par l'OCR (extrait).
CODE_RECEIPT = """SWC ENTERPRISE SDN BHD
OPEN CODE-SR ITEM
0025679 U 3x8. 00 24.00 S
0025679 U Ix7.00 7.00 S
PD 3.20 -3.80
STAR 12X13 (1X180)
0020323 PKT 1x1.00 1.00 S
STAR 15X16 AA (1X120)
0020324 PKT 1x1.80 1.80 S
Qty 6 Spec. Disc 0.00
Tota] 30. 00
Cash 50.00
"""


# -- réparation --------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Tota] 30. 00", "Total 30.00"),
        ("TOTA1 12.50", "TOTAL 12.50"),
        ("SubTota] 30.00", "Subtotal 30.00"),
        ("S(6%) 28. 30 1.70", "S(6%) 28.30 1.70"),
        ("0025679 U Ix7.00 7.00", "0025679 U 1x7.00 7.00"),
        ("1O5.00", "105.00"),
        ("Ca5h 10.00", "Cash 10.00"),
        ("Sunnary Anount (RM)", "Sunnary Amount (RM)"),
    ],
)
def test_typical_ocr_errors_are_repaired(raw: str, expected: str) -> None:
    assert repair_ocr_text(raw) == expected


@pytest.mark.parametrize(
    "clean",
    ["12 RUE DE LA PAIX", "Total: 1,234.56", "NO. 5, JALAN 3/1", "Tel 03 12 34", "TOTALE 5"],
)
def test_normal_text_is_left_untouched(clean: str) -> None:
    assert repair_ocr_text(clean) == clean


def test_repair_recovers_the_total_misread_by_easyocr() -> None:
    extractor = InformationExtractor(load_config())
    result = extractor.extract_text(CODE_RECEIPT, "150", mode="rules")
    assert result.fields["total"].value == "30.00"


# -- articles sur deux lignes -------------------------------------------------


def test_item_name_is_taken_from_the_line_above_the_code() -> None:
    items, discounts = extract_items_and_discounts(lines_from_text(repair_ocr_text(CODE_RECEIPT)))
    assert [(item["label"], item["code"], item["quantity"], item["price"]) for item in items] == [
        ("0025679", "0025679", 3, 24.0),  # au-dessus : un en-tête, pas un nom
        ("0025679", "0025679", 1, 7.0),
        ("STAR 12X13 (1X180)", "0020323", 1, 1.0),
        ("STAR 15X16 AA (1X120)", "0020324", 1, 1.8),
    ]
    assert discounts == [-3.8]


# -- cohérence ----------------------------------------------------------------


def test_consistent_ticket_is_confirmed() -> None:
    items = [{"price": 24.0}, {"price": 7.0}, {"price": 1.0}, {"price": 1.8}]
    report = check_consistency(items, [-3.8], "30.00")
    assert report["status"] == "ok"
    assert report["expected_total"] == pytest.approx(30.0)


def test_inconsistent_ticket_is_flagged() -> None:
    report = check_consistency([{"price": 10.0}], [], "12.00")
    assert report["status"] == "ecart"
    assert report["difference"] == pytest.approx(2.0)
    assert "ecart" in report["message"]


def test_rounding_is_tolerated_and_missing_data_is_reported() -> None:
    assert check_consistency([{"price": 10.02}], [], "10.00")["status"] == "ok"
    assert check_consistency([], [], "10.00")["status"] == "incomplet"
    assert check_consistency([{"price": 1.0}], [], None)["status"] == "incomplet"


def test_full_extraction_reports_consistency_and_raises_confidence() -> None:
    extractor = InformationExtractor(load_config())
    result = extractor.extract_text(CODE_RECEIPT, "150", mode="rules")
    assert result.checks["status"] == "ok"
    assert result.fields["total"].confidence >= 0.98
    assert result.as_dict()["checks"]["status"] == "ok"
