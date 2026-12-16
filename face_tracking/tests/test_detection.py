"""Tests du détecteur Haar et du filtrage des boîtes."""

import numpy as np

from src.detection import HaarFaceDetector, filter_confidence, non_max_suppression
from src.utils import BBox, load_config


def test_confidence_filter() -> None:
    boxes = [BBox(0, 0, 4, 4, 0.2), BBox(0, 0, 4, 4, 0.9)]
    kept = filter_confidence(boxes, 0.5)
    assert len(kept) == 1
    assert kept[0].confidence == 0.9


def test_nms_suppresses_duplicates() -> None:
    boxes = [
        BBox(0, 0, 20, 20, 0.95),
        BBox(2, 2, 20, 20, 0.80),
        BBox(60, 60, 15, 15, 0.70),
    ]
    kept = non_max_suppression(boxes, 0.3)
    assert len(kept) == 2
    assert kept[0].confidence == 0.95


def test_haar_on_test_image_returns_boxes() -> None:
    config = load_config()
    detector = HaarFaceDetector(config)
    image = np.zeros((180, 180, 3), dtype=np.uint8)
    image[40:140, 50:130] = (180, 160, 140)
    cv2 = __import__("cv2")
    cv2.circle(image, (75, 75), 4, (20, 20, 20), -1)
    cv2.circle(image, (105, 75), 4, (20, 20, 20), -1)
    cv2.ellipse(image, (90, 105), (18, 8), 0, 0, 360, (80, 40, 40), -1)
    boxes = detector.detect(image)
    assert isinstance(boxes, list)
    height, width = image.shape[:2]
    for box in boxes:
        assert box.w > 0 and box.h > 0
        assert 0 <= box.x < width
        assert 0 <= box.y < height
        assert 0.0 <= box.confidence <= 1.0


def test_haar_rejects_empty_frame() -> None:
    import pytest

    detector = HaarFaceDetector(load_config())
    with pytest.raises(ValueError):
        detector.detect(np.array([], dtype=np.uint8))
