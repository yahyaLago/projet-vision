"""Tests géométriques des boîtes."""

from src.utils import BBox, iou


def test_iou_identical() -> None:
    box = BBox(0, 0, 10, 10)
    assert iou(box, box) == 1.0


def test_iou_disjoint() -> None:
    assert iou(BBox(0, 0, 10, 10), BBox(10, 0, 10, 10)) == 0.0


def test_iou_partial() -> None:
    overlap = iou(BBox(0, 0, 10, 10), BBox(5, 0, 10, 10))
    assert abs(overlap - (50 / 150)) < 1e-9


def test_iou_empty_union() -> None:
    assert iou(BBox(0, 0, 0, 10), BBox(0, 0, 0, 10)) == 0.0


def test_clamp_keeps_box_inside() -> None:
    clamped = BBox(-5, -5, 30, 10, confidence=0.4).clamp(20, 20)
    assert clamped.x >= 0 and clamped.y >= 0
    assert clamped.x + clamped.w <= 20
    assert clamped.y + clamped.h <= 20
    assert clamped.confidence == 0.4
