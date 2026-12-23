"""Lecture de bout en bout de tickets générés (``scripts/make_test_receipts.py``).

Ces tickets sont de vraies images (rendu, inclinaison, flou, JPEG) dont la
vérité est connue. Le test lance Tesseract : il est ignoré s'il est absent.
"""

import json
from pathlib import Path

import pytest

from src.data_loader import read_image
from src.extractor import InformationExtractor
from src.utils import load_config

FOLDER = Path(__file__).resolve().parents[1] / "data" / "test_receipts"
CASES = ["ticket_00_scan.jpg", "ticket_01_photo.jpg", "ticket_08_photo.jpg", "ticket_03_whatsapp.jpg"]


@pytest.fixture(scope="module")
def extractor() -> InformationExtractor:
    extractor = InformationExtractor(load_config())
    try:
        extractor._engine()
    except RuntimeError as exc:
        pytest.skip(f"Tesseract absent : {exc}")
    return extractor


@pytest.mark.parametrize("name", CASES)
def test_generated_receipt_is_read_correctly(extractor: InformationExtractor, name: str) -> None:
    truth = json.loads((FOLDER / "verite.json").read_text(encoding="utf-8"))[name]
    result = extractor.extract_image(read_image(FOLDER / name), source=name)
    assert truth["company"].lower() in str(result.fields["company"].value).lower()
    assert result.fields["date"].value == truth["date"]
    assert result.fields["total"].value == truth["total"]
    assert result.fields["payment_method"].value == truth["payment_method"]
