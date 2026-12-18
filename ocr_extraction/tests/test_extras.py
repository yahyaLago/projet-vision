"""Tests des améliorations de l'OCR : ordre des dates, TVA, paiement,
devise, articles et choix du moteur."""

import pytest

from src.extraction_rules import extract_extra_fields, extract_items, infer_day_first
from src.extractor import InformationExtractor
from src.ocr import TesseractOcr, create_ocr_engine, lines_from_text
from src.utils import load_config

FRENCH_RECEIPT = """BOULANGERIE DU PORT
12 RUE DE LA PAIX 75002 PARIS
04/05/2024
2 x CROISSANT 2,40
BAGUETTE 1,10
CAFE 1,80
TOTAL TTC 5,30 EUR
TVA 5,5% 0,28
PAYE PAR CB VISA
"""

US_RECEIPT = """CORNER DELI
04/05/2024
SANDWICH $6.50
TOTAL $6.50
CASH
"""


def test_unambiguous_date_decides_the_order() -> None:
    lines = lines_from_text("SHOP\n25/12/2018\n03/04/2019")
    day_first, reason = infer_day_first(lines, default=False)
    assert day_first is True
    assert "25/12/2018" in reason


def test_currency_decides_ambiguous_date() -> None:
    assert infer_day_first(lines_from_text(FRENCH_RECEIPT), default=False)[0] is True
    assert infer_day_first(lines_from_text(US_RECEIPT), default=True)[0] is False


def test_no_hint_keeps_default() -> None:
    lines = lines_from_text("SHOP\n04/05/2024\nTOTAL 3.00")
    assert infer_day_first(lines, default=True) == (
        True,
        "valeur par defaut de la configuration",
    )


def test_full_extraction_reads_dates_by_context() -> None:
    extractor = InformationExtractor(load_config())
    french = extractor.extract_text(FRENCH_RECEIPT, "fr", mode="rules")
    american = extractor.extract_text(US_RECEIPT, "us", mode="rules")
    assert french.fields["date"].value == "2024-05-04"
    assert american.fields["date"].value == "2024-04-05"
    assert "jour/mois" in french.date_order


def test_extra_fields() -> None:
    fields = extract_extra_fields(lines_from_text(FRENCH_RECEIPT))
    assert fields["vat"].value == "0.28"  # le taux 5,5 % n'est pas pris
    assert fields["payment_method"].value == "card"
    assert fields["currency"].value == "EUR"
    us = extract_extra_fields(lines_from_text(US_RECEIPT))
    assert us["payment_method"].value == "cash"
    assert us["currency"].value == "USD"
    assert us["vat"].value is None


def test_items_are_listed_with_quantity() -> None:
    items = extract_items(lines_from_text(FRENCH_RECEIPT))
    assert items == [
        {"label": "CROISSANT", "code": None, "quantity": 2, "price": 2.4},
        {"label": "BAGUETTE", "code": None, "quantity": 1, "price": 1.1},
        {"label": "CAFE", "code": None, "quantity": 1, "price": 1.8},
    ]


def test_result_json_contains_new_fields() -> None:
    extractor = InformationExtractor(load_config())
    payload = extractor.extract_text(FRENCH_RECEIPT, "fr", mode="rules").as_dict()
    assert payload["fields"]["vat"]["value"] == pytest.approx(0.28)
    assert len(payload["items"]) == 3
    assert payload["date_order"]


def test_engine_factory() -> None:
    config = load_config()
    config["ocr"]["engine"] = "inconnu"
    with pytest.raises(ValueError):
        create_ocr_engine(config)


def test_tesseract_engine_when_installed() -> None:
    config = load_config()
    try:
        engine = create_ocr_engine(config)
    except RuntimeError:
        pytest.skip("Tesseract non installe sur cette machine.")
    assert isinstance(engine, TesseractOcr)


# -- règles améliorées sur des tickets réels (SROIE) -------------------------

MALAYSIAN_RECEIPT = """TAN WOON YANN
BOOK TA .K(TAMAN DAYA) SDN BHD
789417-W
NO.53 55,57 & 59, JALAN SAGU 18,
TAMAN DAYA,
81100 JOHOR BAHRU,
JOHOR.
DOCUMENT NO : TD01167104
DATE: 25/12/2018 8:13:39 PM
TOTAL QTY: 3
SUB TOTAL (RM) : 8.49
TOTAL GST 6% : 0.51
TOTAL : 9.00
CASH 10.00
CHANGE 1.00
"""


def test_total_skips_quantity_subtotal_tax_and_cash() -> None:
    from src.extraction_rules import extract_fields

    fields = extract_fields(lines_from_text(MALAYSIAN_RECEIPT), load_config())
    assert fields["total"].value == "9.00"


def test_subtotal_is_only_a_fallback() -> None:
    from src.extraction_rules import extract_fields

    fields = extract_fields(lines_from_text("SHOP\nSUB TOTAL 8.49\nCASH 10.00"), load_config())
    assert fields["total"].value == "8.49"


def test_rounded_total_beats_plain_total() -> None:
    from src.extraction_rules import extract_fields

    text = "SHOP\nTOTAL 60.31\nROUNDING -0.01\nTOTAL ROUNDED 60.30"
    assert extract_fields(lines_from_text(text), load_config())["total"].value == "60.30"


def test_multiline_address_block() -> None:
    from src.extraction_rules import extract_fields

    fields = extract_fields(lines_from_text(MALAYSIAN_RECEIPT), load_config())
    assert fields["address"].value == (
        "NO.53 55,57 & 59, JALAN SAGU 18, TAMAN DAYA, 81100 JOHOR BAHRU, JOHOR."
    )


def test_company_with_legal_suffix_and_without_registration() -> None:
    from src.extraction_rules import extract_fields

    fields = extract_fields(lines_from_text(MALAYSIAN_RECEIPT), load_config())
    assert fields["company"].value == "BOOK TA .K(TAMAN DAYA) SDN BHD"
    text = "ASIA MART (SA0264195-T) SDN BHD\n12 JALAN BESAR\nTOTAL 3.00"
    assert extract_fields(lines_from_text(text), load_config())["company"].value == (
        "ASIA MART SDN BHD"
    )


def test_street_number_is_not_an_invoice_number() -> None:
    from src.extraction_rules import find_invoice

    assert find_invoice("NO. 5, JALAN BESAR") is None
    assert find_invoice("INVOICE NO: INV-2024-015") == "INV-2024-015"


def test_total_line_with_time_is_rejected() -> None:
    from src.extraction_rules import total_from_line

    assert total_from_line("DATE 25/12/2018 813,39 PM") is None
    assert total_from_line("TOTAL (RM): 9.00") == "9.00"
