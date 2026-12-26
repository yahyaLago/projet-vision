"""Tests du redressement et du pipeline texte."""

import numpy as np
import pytest

from src.data_loader import make_synthetic_documents
from src.extractor import InformationExtractor
from src.preprocessing import Preprocessor
from src.utils import load_config


def test_deskew_recovers_a_rotated_page() -> None:
    config = load_config()
    processor = Preprocessor(config)
    image = np.full((240, 320), 255, dtype=np.uint8)
    for top in (40, 80, 120, 160, 200):
        image[top : top + 6, 30:290] = 0
    import cv2

    matrix = cv2.getRotationMatrix2D((160, 120), 8.0, 1.0)
    rotated = cv2.warpAffine(image, matrix, (320, 240), borderValue=255)
    angle = processor.estimate_skew(rotated)
    corrected, applied = processor.deskew(rotated)
    assert abs(abs(angle) - 8.0) < 1.5 or abs(abs(applied) - 8.0) < 1.5
    assert corrected.shape == rotated.shape


def test_empty_image_is_rejected() -> None:
    with pytest.raises(ValueError):
        Preprocessor(load_config()).apply(np.array([], dtype=np.uint8))


def test_rules_pipeline_on_synthetic_receipt() -> None:
    config = load_config()
    document = make_synthetic_documents(config, count=1)[0]
    text = "\n".join(line.text for line in document.lines)
    result = InformationExtractor(config).extract_text(
        text, source="fixture", mode="rules"
    )
    assert result.fields["company"].value == document.truth["company"]
    assert result.fields["date"].value == document.truth["date"]
    assert result.fields["total"].value == document.truth["total"]
    assert result.fields["invoice_number"].value == document.truth["invoice_number"]


def test_hybrid_on_a_small_corpus(tmp_path) -> None:
    config = load_config()
    config["classifier"]["synthetic_documents"] = 40
    config["paths"]["classifier_path"] = str(tmp_path / "model.joblib")
    from src.data_loader import split_documents
    from src.extractor import examples_from_documents
    from src.line_classifier import LineClassifier

    documents = make_synthetic_documents(config, count=40)
    train, test = split_documents(documents, config)
    classifier = LineClassifier(config).fit(examples_from_documents(train))
    extractor = InformationExtractor(config, classifier=classifier)
    hits = 0
    for document in test:
        result = extractor.extract_lines(
            document.lines, source=document.source, mode="hybrid"
        )
        if result.fields["total"].value == document.truth["total"]:
            hits += 1
    assert hits / len(test) >= 0.8
